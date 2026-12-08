"""
hx.py
=====
Heat-exchanger model for the UCF molten salt loop. The solver (steady_state_solver.py) calls it for the
cells that belong to the HXCoil piece of the loop.

    TubeInTube(...)                         tube-in-tube HX, divided into axial segments, each with
                                            salt (ANNULUS), inner tube wall and sCO2 (INNER tube);
                                            sCO2 inlet T and flow and outlet (or inlet) pressure prescribed

TubeInTube in more detail
-------------------------
    The HX is divided into axial segments (the loop's HX cells x sub_segments). Each segment holds
        salt (annulus)  --G_sw-->  inner tube wall  --G_wc-->  sCO2 (inner tube)
        salt (annulus)  --> outer tube --> insulation --> room          (heat loss, shell_loss=True)
    - salt side : annulus Nusselt at the inner wall (VDI Heat Atlas G2, inner wall heated, outer insulated),
                  hydraulic diameter Dh = outer tube ID - inner tube OD
    - wall      : SS316L inner tube; wall node at the geometric-mean radius √(r_i·r_o): half the wall resistance
                  ln(D_o/D_i)/(2πk·dx) on each side (Incropera Eq. 3.33, p. 136)
    - sCO2 side : tube Nusselt (VDI G1) and coil Nusselt (VDI G3) on the curved fraction
    - sCO2 by enthalpy AND local pressure (CoolProp); pressure from the momentum balance (friction,
      acceleration, gravity) marched from the PRESCRIBED sCO2 outlet pressure (or inlet, co2_P_at)
    - prescribed: sCO2 inlet temperature, sCO2 mass flow, sCO2 outlet pressure; salt inlet T and flow
    - steady state now (counter-flow by shooting on the sCO2 outlet); each segment's heat capacities
      (salt, wall, sCO2) and the time derivatives (rates) are ready for the transient solver
    - the loop solver uses the annulus flow area and Dh for the salt pressure drop in the HX cells

The HX length and coil shape come from the HXCoil piece in the loop geometry.

Usage in the notebook (Cell 4):
    HX = TubeInTube(inner_od_in=0.500, inner_wall_in=0.065, outer_od_in=1.250, outer_wall_in=0.065,
                    co2_P_MPa=20, co2_P_at="outlet", co2_T_in_C=200, co2_m_kg_s=0.2, arrangement="counter")
    res = solve_steady(my_loop, hz=33, T_tank=300, hx=HX)       # inside the loop
    HX.solve(T_salt_in_C=300, m_salt_kg_s=1.0, length_m=2.585)  # on its own, with your inlet BCs
"""

import numpy as np
from scipy.optimize import brentq

from correlations import (nusselt, nusselt_annulus_inner, nusselt_coil, re_crit_coil, xi_coil, friction_factor,
                          friction_factor_annulus, wall_factor_liquid, wall_factor_co2,
                          insulation_U, bend_K, k_temp_mat)
from properties import SCO2, HitecSalt, SS316L
from common import INCH, show_rows


# =============================================================
#  Tube-in-tube: salt in the ANNULUS, sCO2 in the INNER tube  (segmented model)
# =============================================================
class TubeInTube:
    """Counter- (or parallel-) flow tube-in-tube HX, divided into axial segments.
    Salt flows in the annulus, sCO2 inside the inner tube; both tubes SS316/316L.

    Each segment k has three temperatures (states) and the sCO2 pressure:
        T_s[k]  salt            (annulus)
        T_w[k]  inner tube wall (node at the geometric-mean radius: half the wall resistance on each side, Incropera Eq. 3.33)
        h_c[k]  sCO2 enthalpy   (T_c from h_c and the local P_c, CoolProp)
        P_c[k]  sCO2 pressure   (marched from the PRESCRIBED sCO2 outlet pressure, or from the inlet)
    and three heat capacities, kept for the transient solver:
        C_s = rho_s A_s dx cp_s     salt in the annulus
        C_w = rho_w A_w dx cp_w     inner tube wall
        M_c = rho_c A_c dx          sCO2 mass (its energy equation is written in enthalpy)

    Segment equations (finite volume, upwind node = segment outlet in each fluid's flow direction):
        salt : C_s dT_s/dt = m cp (T_s,up - T_s) - G_sw (T_s - T_w) - U_loss (T_s - T_amb)
        wall : C_w dT_w/dt = G_sw (T_s - T_w) - G_wc (T_w - T_c)
        sCO2 : M_c dh_c/dt = m_c (h_c,up - h_c) + G_wc (T_w - T_c)
        G_sw = 1 / (R_salt film + R_wall/2),   G_wc = 1 / (R_wall/2 + R_sCO2 film)
        sCO2 momentum (quasi-steady): dP = friction (straight + coil) + acceleration + gravity
    Steady state (this class, now): all d/dt = 0, solved segment by segment; counter-flow by shooting on
    the sCO2 outlet enthalpy, then the sCO2 pressure profile is updated and the march repeated.
    rates(...) gives the d/dt terms for the transient solver (later).

    inner_od_in, inner_wall_in : inner tube (sCO2 inside) [inch]    e.g. 0.500 x 0.065
    outer_od_in, outer_wall_in : outer tube (salt between)  [inch]   e.g. 1.250 x 0.065
    co2_P_MPa                  : prescribed sCO2 pressure [MPa], at the end given by co2_P_at
    co2_P_at                   : "outlet" (as in the paper) or "inlet"
    co2_T_in_C, co2_m_kg_s     : prescribed sCO2 inlet temperature [°C] and mass flow [kg/s]
    arrangement                : "counter" (sCO2 enters at the salt outlet end) or "parallel"
    shell_loss                 : salt loses heat through the outer tube + insulation to the room
    coil_correction            : sCO2 heat transfer in the coil (VDI Heat Atlas G3, Eq. 13)
    salt_coil_correction       : salt (annulus) heat transfer in the coil: VDI G3 Eq. 13 coil / straight ratio
                                 on the annulus hydraulic diameter (Dh / D_coil), times the annulus Nu
    coil_extent                : length that gets the coil effect: "bends" (180° bends only, 56 %),
                                 "coil" (all turns incl. the short straights between bends, 81 %; default:
                                 the straights are only ~17 d (sCO2) / ~10 Dh (salt) long, so the secondary
                                 flow from one bend has not decayed before the next), "all" (whole HX length)
    coil_friction              : sCO2 friction with the coil factor (VDI G3 Eq. 14); False = straight tube
                                 (VDI G3 Eq. 14 is fitted for Re up to ~1e5; it over-predicted the CFD drop)
    co2_bend_loss              : sCO2 turning loss in the 180° bends (excess over the arc friction, like the
                                 salt): Idelchik turning loss ζ_l per 180° bend, spread along the HX
    sub_segments               : HX segments per loop cell (loop cells are ~5 cm; 4 -> ~1.2 cm segments)

    Inside the loop:   res = solve_steady(my_loop, ..., hx=HX)     (salt inlet comes from the loop)
    On its own:        HX.solve(T_salt_in_C=300, m_salt_kg_s=1.0, length_m=2.585)
    """

    name = "tube-in-tube, segmented (salt annulus / wall / sCO2 inner tube)"

    def __init__(self, inner_od_in, inner_wall_in, outer_od_in, outer_wall_in,
                 co2_P_MPa, co2_T_in_C, co2_m_kg_s, arrangement="counter", co2_P_at="outlet",
                 wall=SS316L, co2_roughness=1.5e-6, salt_roughness=1.5e-6, shell_loss=True,
                 coil_correction=True, sub_segments=4, salt_coil_correction=True, coil_extent="coil",
                 coil_friction=False, co2_bend_loss=True):
        if arrangement not in ("counter", "parallel"):
            raise ValueError('arrangement must be "counter" or "parallel"')
        if coil_extent not in ("bends", "coil", "all"):
            raise ValueError('coil_extent must be "bends", "coil" or "all"')
        if co2_P_at not in ("outlet", "inlet"):
            raise ValueError('co2_P_at must be "outlet" or "inlet"')
        # geometry [m]
        self.inner_od_in, self.inner_wall_in = inner_od_in, inner_wall_in
        self.outer_od_in, self.outer_wall_in = outer_od_in, outer_wall_in
        self.D_ci = (inner_od_in - 2 * inner_wall_in) * INCH       # inner tube ID  (sCO2 flow)
        self.D_co = inner_od_in * INCH                             # inner tube OD  (salt side, heated wall)
        self.D_si = (outer_od_in - 2 * outer_wall_in) * INCH       # outer tube ID  (salt outer boundary)
        self.t_shell = outer_wall_in * INCH
        if inner_wall_in >= inner_od_in / 2 or outer_wall_in >= outer_od_in / 2:
            raise ValueError("Tube wall must be thinner than half the OD.")
        if self.D_si <= self.D_co:
            raise ValueError(f"Outer tube ID {self.D_si*1e3:.2f} mm must be larger than the inner tube OD "
                             f"{self.D_co*1e3:.2f} mm.")
        self.A_c = np.pi / 4 * self.D_ci ** 2                      # sCO2 flow area
        self.A_s = np.pi / 4 * (self.D_si ** 2 - self.D_co ** 2)   # salt (annulus) flow area
        self.A_w = np.pi / 4 * (self.D_co ** 2 - self.D_ci ** 2)   # inner tube wall cross-section
        self.Dh_s = self.D_si - self.D_co                          # salt hydraulic diameter
        self.a = self.D_co / self.D_si                             # annulus diameter ratio
        # fluids, boundary conditions, options
        self.P_set = float(co2_P_MPa) * 1e6                        # prescribed sCO2 pressure [Pa]
        self.P_at = co2_P_at
        self.co2 = SCO2(co2_P_MPa)                                 # CoolProp state (any P via h_TP / state_hP)
        self.P = self.P_set                                        # set sCO2 pressure (property tables, Cell 5)
        self.Tc_in = float(co2_T_in_C)
        self.mc = float(co2_m_kg_s)
        self.arrangement = arrangement
        self.wall = wall
        self.rough_c, self.rough_s = co2_roughness, salt_roughness
        self.shell_loss = shell_loss
        self.coil_correction = coil_correction
        self.salt_coil_correction = salt_coil_correction
        self.coil_extent = coil_extent
        self.coil_friction = coil_friction
        self.co2_bend_loss = co2_bend_loss
        self._fc = 0.0                                             # fraction of the length with the coil effect
        self.sub = max(1, int(sub_segments))
        self._coil = None
        self._geom = None
        self._L = 1.0                                              # HX length [m] (set by march)
        self.last = None

    # ---- what the loop solver needs for the HX cells ----
    def salt_flow(self):
        """(hydraulic diameter [m], flow area [m²], roughness [m]) of the salt passage (annulus)."""
        return self.Dh_s, self.A_s, self.rough_s

    def salt_annulus_ratio(self):
        """a = inner tube OD / outer tube ID of the salt annulus (for the annulus friction factor)."""
        return self.a

    def shell_U_per_m(self, ins_t, k_ins, h_out, T_wall=None, T_amb=25.0):
        """Heat-loss conductance from the salt to the room per metre of HX [W/m-K]
        (outer tube wall + insulation + outside air). 0 if shell_loss is False."""
        if not self.shell_loss:
            return 0.0
        return insulation_U(self.D_si, self.t_shell, ins_t, k_ins, h_out, T_wall=T_wall, T_amb=T_amb)

    # ---- heat transfer and friction ----
    @staticmethod
    def _gn_coil_ratio(Re, Pr, dD):
        """Coiled-tube Nu (VDI G3) over the straight-tube Nu (VDI G1, developed), same Re and Pr."""
        return float(nusselt_coil(Re, Pr, dD) / nusselt(Re, Pr, 0.0))

    def _salt_h(self, salt, T, m, Tw=None):
        """Salt film coefficient at the inner-tube wall [W/m²-K] and Re: VDI G2 (annulus, inner wall heated,
        outer insulated), wall factor (Pr/Pr_w)^0.11, coil enhancement on the curved fraction."""
        cp, mu, k = float(salt.cp(T)), float(salt.mu(T)), float(salt.k(T))
        Re = m * self.Dh_s / (self.A_s * mu)
        Pr = cp * mu / k
        nu = float(nusselt_annulus_inner(Re, Pr, self.a, self.Dh_s / self._L))
        if Tw is not None:
            Pr_w = float(salt.cp(Tw)) * float(salt.mu(Tw)) / float(salt.k(Tw))
            nu *= float(wall_factor_liquid(Pr, Pr_w))                       # VDI G2 Eq. 21 / G1 Eq. 40
        if self.salt_coil_correction and self._geom is not None and self._fc > 0:
            # annulus in a coil: VDI G3 / G1 ratio on the hydraulic diameter (no source for coiled annuli)
            r = self._gn_coil_ratio(Re, Pr, self.Dh_s / self._geom["D_coil"])
            nu *= (1 - self._fc) + self._fc * r
        return nu * k / self.Dh_s, Re

    def _co2_h_f(self, rho, cp, mu, k, Tc=None, Tw=None):
        """sCO2 film coefficient [W/m²-K], Darcy friction factor and Re.
        Straight part: VDI G1; coiled part (fraction F of the length): VDI G3; wall factor VDI G1 Eq. 41."""
        Re = self.mc * self.D_ci / (self.A_c * mu)
        Pr = cp * mu / k
        nu = float(nusselt(Re, Pr, self.D_ci / self._L))                    # VDI G1 Eq. 25/26/29
        f = float(friction_factor(Re, self.rough_c / self.D_ci))
        if self._coil is not None:
            dD = self.D_ci / self._coil["D_coil"]
            fb = self._fc
            nu = (1 - fb) * nu + fb * float(nusselt_coil(Re, Pr, dD))          # VDI G3 Eq. 4, 12-16
            if self.coil_friction and Re > re_crit_coil(dD):
                f = (1 - fb) * f + fb * float(xi_coil(Re, dD))                 # VDI G3 Eq. 14
        if Tc is not None and Tw is not None:
            nu *= float(wall_factor_co2(Tc, Tw))                               # VDI G1 Eq. 41, n = 0.12
        return nu * k / self.D_ci, f, Re

    # ---- segments ----
    def _segments(self, cells):
        """Split the loop's HX cells into sub-segments (salt flow order)."""
        n = self.sub
        g = {"dx": [], "Ue": [], "Te": [], "dz": [], "cell": []}
        for j, c in enumerate(cells):
            for _ in range(n):
                g["dx"].append(c["dx"] / n)
                g["Ue"].append(c.get("Ue", 0.0) / n)
                g["Te"].append(c.get("T_ext", 25.0))
                g["dz"].append(c.get("dz", 0.0) / n)
                g["cell"].append(j)
        return {k: np.array(v) for k, v in g.items()}

    def _conductances(self, seg, k, salt, Ts, Tw, rho, cp, mu, kc, m, Tc=None):
        """(G_sw, G_wc, h_s, h_c, f_c, Re_s, Re_c) for segment k."""
        dx = seg["dx"][k]
        h_s, Re_s = self._salt_h(salt, Ts, m, Tw)
        h_c, f_c, Re_c = self._co2_h_f(rho, cp, mu, kc, Tc, Tw)
        k_w = float(self.wall.k(Tw))
        R_w = np.log(self.D_co / self.D_ci) / (2 * np.pi * k_w * dx)
        G_sw = 1.0 / (1.0 / (h_s * np.pi * self.D_co * dx) + 0.5 * R_w)
        G_wc = 1.0 / (0.5 * R_w + 1.0 / (h_c * np.pi * self.D_ci * dx))
        return G_sw, G_wc, h_s, h_c, f_c, Re_s, Re_c

    # ---- steady state: one pass in the salt direction for a given sCO2 pressure profile ----
    def _pass(self, seg, salt, T_in, m, h_start, P):
        """Counter: h_start = sCO2 node enthalpy of the FIRST segment (= sCO2 outlet).
        Parallel: h_start = sCO2 inlet enthalpy.  Returns (state dict, h at the far end)."""
        n = len(seg["dx"])
        st = {k: np.empty(n) for k in ("Ts", "Tw", "Tc", "hc", "q", "ql", "Gsw", "Gwc", "hs", "hcf",
                                       "fc", "Res", "Rec", "rhoc")}
        Ts_up, hc = T_in, h_start
        for k in range(n):
            h_node = hc       # counter: sCO2 node of k (its outlet) is known; parallel: first guess
            Ts = Ts_up
            co2_state = self.co2.state_hP(h_node, P[k])
            Tw = None
            Ue, Te = seg["Ue"][k], seg["Te"][k]
            for it in range(4):                                   # property / parallel-flow iterations
                if it and self.arrangement == "parallel":
                    co2_state = self.co2.state_hP(h_node, P[k])
                Tc, rho, cpc, mu, kc = co2_state
                if Tw is None:
                    Tw = 0.5 * (Ts + Tc)
                G_sw, G_wc, h_s, h_c, f_c, Re_s, Re_c = self._conductances(seg, k, salt, Ts, Tw, rho, cpc, mu, kc, m, Tc)
                UA = 1.0 / (1.0 / G_sw + 1.0 / G_wc)
                cp_s = float(salt.cp(Ts))
                # salt: m cp_s(Ts) (Ts_up - Ts) = UA (Ts - Tc) + Ue (Ts - Te)   (cp at the node, as in rates)
                Ts = (m * cp_s * Ts_up + UA * Tc + Ue * Te) / (m * cp_s + UA + Ue)
                q = UA * (Ts - Tc)
                Tw = Ts - q / G_sw
                if self.arrangement == "parallel":
                    h_node = hc + q / self.mc                     # sCO2 node = inlet face + heat gained
            st["Ts"][k], st["Tw"][k], st["Tc"][k], st["hc"][k] = Ts, Tw, Tc, h_node
            st["q"][k], st["ql"][k] = q, seg["Ue"][k] * (Ts - seg["Te"][k])
            st["Gsw"][k], st["Gwc"][k], st["hs"][k], st["hcf"][k] = G_sw, G_wc, h_s, h_c
            st["fc"][k], st["Res"][k], st["Rec"][k], st["rhoc"][k] = f_c, Re_s, Re_c, rho
            Ts_up = Ts
            if self.arrangement == "counter":
                hc = min(max(h_node - q / self.mc, self._h_lo), self._h_hi)   # sCO2 node of k+1
            else:
                hc = h_node
        return st, hc

    def _pressure(self, seg, st):
        """sCO2 pressure at each segment node from the momentum balance, marched from the prescribed end.
        Returns (P per segment [Pa], P_in, P_out, (friction, acceleration, gravity) [Pa])."""
        n = len(seg["dx"])
        order = np.arange(n)[::-1] if self.arrangement == "counter" else np.arange(n)   # sCO2 flow order
        G = self.mc / self.A_c
        dp_f, dp_a, dp_g, dp_b = np.empty(n), np.empty(n), np.empty(n), np.zeros(n)
        geo, L_hx = self._geom, float(np.sum(seg["dx"]))
        rho = st["rhoc"]
        for idx, k in enumerate(order):
            rho_up = rho[order[idx - 1]] if idx > 0 else rho[k]
            dz_c = -seg["dz"][k] if self.arrangement == "counter" else seg["dz"][k]   # sCO2 rise in segment
            dp_f[k] = st["fc"][k] * seg["dx"][k] / self.D_ci * G ** 2 / (2 * rho[k])
            dp_a[k] = G ** 2 * (1.0 / rho[k] - 1.0 / rho_up)
            dp_g[k] = rho[k] * 9.81 * dz_c
            if self.co2_bend_loss and geo:                         # turning loss of the 180° bends, spread
                K = float(bend_K(st["Rec"][k], geo["R"] / self.D_ci, 180.0, self.rough_c / self.D_ci,
                                 excess=True))
                dp_b[k] = geo["bends"] * K * G ** 2 / (2 * rho[k]) * seg["dx"][k] / L_hx
        dp = dp_f + dp_a + dp_g + dp_b                             # pressure DROP across each segment
        P = np.empty(n)
        if self.P_at == "outlet":
            Pf = self.P_set
            for k in order[::-1]:                                  # from the sCO2 outlet back to the inlet
                P[k] = Pf + 0.5 * dp[k]
                Pf += dp[k]
            P_in, P_out = Pf, self.P_set
        else:
            Pf = self.P_set
            for k in order:
                P[k] = Pf - 0.5 * dp[k]
                Pf -= dp[k]
            P_in, P_out = self.P_set, Pf
        return P, P_in, P_out, (dp_f.sum(), dp_a.sum(), dp_g.sum(), dp_b.sum())

    def _steady(self, seg, salt, T_in, m, P):
        """Thermal solution for a fixed pressure profile."""
        P_in_end = P[-1] if self.arrangement == "counter" else P[0]    # sCO2 inlet end
        h_in = self.co2.h_TP(self.Tc_in, P_in_end)
        self._h_in = h_in
        if self.arrangement == "parallel":
            return self._pass(seg, salt, T_in, m, h_in, P)[0]
        P_out_end = P[0]
        def miss(h_guess):
            st, h_end = self._pass(seg, salt, T_in, m, h_guess, P)
            return h_end - h_in
        if self.Tc_in >= T_in:                                   # sCO2 hotter than the salt: it heats it
            h_lo, h_hi = self.co2.h_TP(T_in + 1e-6, P_out_end), self.co2.h_TP(self.Tc_in, P_out_end)
        else:
            h_lo, h_hi = self.co2.h_TP(self.Tc_in, P_out_end), self.co2.h_TP(T_in - 1e-6, P_out_end)
        h_guess = brentq(miss, h_lo, h_hi, xtol=1e-6) if miss(h_lo) * miss(h_hi) < 0 else h_lo
        return self._pass(seg, salt, T_in, m, h_guess, P)[0]

    def march(self, cells, salt, T_in, m):
        """Steady state, called by the loop solver for the HX cells (salt inlet T_in [°C], flow m [kg/s])."""
        coil = cells[0].get("coil") if cells else None
        self._coil = coil if (self.coil_correction and coil) else None
        self._geom = coil
        seg = self._segments(cells)
        self._L = float(seg["dx"].sum())
        if coil:
            L_hx = float(seg["dx"].sum())
            self._fc = {"bends": coil["bend_fraction"],
                        "coil": min(1.0, coil["coils"] * coil.get("turn", 0.0) / L_hx) if coil.get("turn") else coil["bend_fraction"],
                        "all": 1.0}[self.coil_extent]
        else:
            self._fc = 0.0
        n = len(seg["dx"])
        Tlo, Thi = min(self.Tc_in, T_in) - 100.0, max(self.Tc_in, T_in) + 100.0
        self._h_lo = self.co2.h_TP(max(Tlo, -20.0), self.P_set)
        self._h_hi = self.co2.h_TP(Thi, self.P_set)
        P = np.full(n, self.P_set)
        for _ in range(10):                                        # pressure <-> temperature iterations
            st = self._steady(seg, salt, T_in, m, P)
            P_new, P_in, P_out, dps = self._pressure(seg, st)
            if np.max(np.abs(P_new - P)) < 0.1:                    # st was solved with this P: consistent
                break
            P = P_new

        # ---- back to the loop cells ----
        nc = len(cells)
        r = {k: np.empty(nc) for k in ("T_out", "T_mid", "Tw", "q_salt", "q_hx", "q_loss")}
        for j in range(nc):
            ks = np.where(seg["cell"] == j)[0]
            r["T_out"][j] = st["Ts"][ks[-1]]
            r["T_mid"][j] = st["Ts"][ks].mean()
            r["Tw"][j] = st["Tw"][ks].mean()
            r["q_hx"][j], r["q_loss"][j] = st["q"][ks].sum(), st["ql"][ks].sum()
            r["q_salt"][j] = -(r["q_hx"][j] + r["q_loss"][j])

        # ---- heat capacities (for the transient solver) ----
        rho_s = np.array([float(salt.rho(T)) for T in st["Ts"]])
        cp_s = np.array([float(salt.cp(T)) for T in st["Ts"]])
        C_s = rho_s * self.A_s * seg["dx"] * cp_s
        C_w = np.array([float(self.wall.rho(T)) * float(self.wall.cp(T)) for T in st["Tw"]]) * self.A_w * seg["dx"]
        M_c = st["rhoc"] * self.A_c * seg["dx"]
        cp_c = np.array([self.co2.state_hP(h, p)[2] for h, p in zip(st["hc"], P)])
        self.state = {"Ts": st["Ts"].copy(), "Tw": st["Tw"].copy(), "hc": st["hc"].copy(), "P": P.copy()}
        self.seg = seg

        # ---- results ----
        Q = float(st["q"].sum())
        Ts_in, Ts_out = T_in, float(st["Ts"][-1])
        h_out = st["hc"][0] if self.arrangement == "counter" else st["hc"][-1]
        Tc_out = st["Tc"][0] if self.arrangement == "counter" else st["Tc"][-1]
        if self.arrangement == "counter":
            d1, d2 = Ts_in - Tc_out, Ts_out - self.Tc_in
        else:
            d1, d2 = Ts_in - self.Tc_in, Ts_out - Tc_out
        lmtd = (d1 - d2) / np.log(d1 / d2) if d1 > 0 and d2 > 0 and abs(d1 - d2) > 1e-9 else 0.5 * (d1 + d2)
        cp_m = float(salt.cp(0.5 * (Ts_in + Ts_out)))
        Q_max = min(m * cp_m * (Ts_in - self.Tc_in), self.mc * (self.co2.h_TP(Ts_in, P_out) - self._h_in))
        # salt friction in the annulus (information only; the loop solver does the salt side itself)
        rho_m = float(salt.rho(st["Ts"].mean()))
        v_s = m / (rho_m * self.A_s)
        dp_s = float(sum(friction_factor_annulus(Re, self.a, self.rough_s / self.Dh_s) * dx / self.Dh_s * 0.5 * rho_m * v_s ** 2
                         for Re, dx in zip(st["Res"], seg["dx"])))
        L = float(seg["dx"].sum())
        v_c = self.mc / (st["rhoc"] * self.A_c)
        tau_w = C_w / (st["Gsw"] + st["Gwc"])                     # wall response time of each segment
        self.last = {
            "T_salt_in": Ts_in, "T_salt_out": Ts_out, "T_co2_in": self.Tc_in, "T_co2_out": Tc_out,
            "h_co2_out": h_out, "m_salt": m, "duty_W": Q, "loss_W": float(st["ql"].sum()), "LMTD": lmtd,
            "UA": Q / lmtd if lmtd else np.nan, "eff": Q / Q_max if Q_max else np.nan, "L": L, "n_seg": n,
            "h_salt": float(st["hs"].mean()), "h_co2": float(st["hcf"].mean()),
            "Re_salt": float(st["Res"].mean()), "Re_co2": float(st["Rec"].mean()),
            "v_salt": v_s, "v_co2": float(v_c.mean()),
            "P_co2_in": P_in, "P_co2_out": P_out, "dp_co2": P_in - P_out, "dp_parts": dps, "dp_salt": dp_s,
            "x_rel": np.cumsum(seg["dx"]) - 0.5 * seg["dx"], "Tc_cells": st["Tc"].copy(),
            "Ts_cells": st["Ts"].copy(), "Tw_cells": st["Tw"].copy(), "P_cells": P.copy(),
            "C_salt": float(C_s.sum()), "C_wall": float(C_w.sum()), "C_co2": float((M_c * cp_c).sum()),
            "t_salt": L / v_s, "t_co2": float(np.sum(seg["dx"] / v_c)), "tau_wall": float(np.median(tau_w)),
            "C_s": C_s, "C_w": C_w, "M_c": M_c}
        return r

    # ---- transient equations (for the transient solver, later) ----
    def rates(self, Ts, Tw, hc, T_salt_in, m, salt=HitecSalt, Tc_in=None, mc=None, P=None):
        """d/dt of the segment states (dTs/dt [K/s], dTw/dt [K/s], dhc/dt [J/kg-s]) for the CURRENT
        boundary conditions: salt inlet T and flow, sCO2 inlet T and flow (default: the set values).
        Uses the segments, capacities and pressure profile of the last steady solution (march/solve).
        At a steady solution all three are ~0 (check_steady)."""
        if self.last is None:
            raise RuntimeError("Run a steady solution first (march or solve).")
        seg, d = self.seg, self.last
        mc = self.mc if mc is None else float(mc)
        P = self.state["P"] if P is None else P
        mc_save, self.mc = self.mc, mc
        n = len(Ts)
        dTs, dTw, dhc = np.empty(n), np.empty(n), np.empty(n)
        h_in = self.co2.h_TP(self.Tc_in if Tc_in is None else Tc_in, P[-1] if self.arrangement == "counter" else P[0])
        for k in range(n):
            Tc, rho, cpc, mu, kc = self.co2.state_hP(hc[k], P[k])
            G_sw, G_wc = self._conductances(seg, k, salt, Ts[k], Tw[k], rho, cpc, mu, kc, m, Tc)[:2]
            Ts_up = T_salt_in if k == 0 else Ts[k - 1]
            if self.arrangement == "counter":
                h_up = h_in if k == n - 1 else hc[k + 1]
            else:
                h_up = h_in if k == 0 else hc[k - 1]
            q_sw, q_wc = G_sw * (Ts[k] - Tw[k]), G_wc * (Tw[k] - Tc)
            q_l = seg["Ue"][k] * (Ts[k] - seg["Te"][k])
            dTs[k] = (m * float(salt.cp(Ts[k])) * (Ts_up - Ts[k]) - q_sw - q_l) / d["C_s"][k]
            dTw[k] = (q_sw - q_wc) / d["C_w"][k]
            dhc[k] = (mc * (h_up - hc[k]) + q_wc) / d["M_c"][k]
        self.mc = mc_save
        return dTs, dTw, dhc

    def check_steady(self, salt=HitecSalt):
        """Largest |d/dt| at the last steady solution (should be ~0): (salt K/s, wall K/s, sCO2 K/s)."""
        s, d = self.state, self.last
        dTs, dTw, dhc = self.rates(s["Ts"], s["Tw"], s["hc"], d["T_salt_in"], d["m_salt"], salt)
        cp_c = np.array([self.co2.state_hP(h, p)[2] for h, p in zip(s["hc"], s["P"])])
        return float(np.abs(dTs).max()), float(np.abs(dTw).max()), float(np.abs(dhc / cp_c).max())

    # ---- standalone: your own inlet boundary conditions ----
    def solve(self, T_salt_in_C, m_salt_kg_s, length_m, salt=HitecSalt, dx=0.05, coil=None,
              T_amb=25.0, ins_t=0.05, k_ins=k_temp_mat, h_out=10.0, show=True):
        """Run the HX on its own with known inlet conditions (no loop).
        T_salt_in_C, m_salt_kg_s : salt inlet temperature [°C] and mass flow [kg/s]
        length_m                 : HX length [m];  coil: the HXCoil coil dict (None = straight)
        (sCO2 inlet T, flow and the prescribed pressure are the ones given when the HX was created.)"""
        n = max(2, int(round(length_m / dx)))
        U = self.shell_U_per_m(ins_t, k_ins, h_out, T_wall=float(T_salt_in_C), T_amb=T_amb)
        cells = [{"dx": length_m / n, "Ue": U * length_m / n, "T_ext": T_amb, "coil": coil} for _ in range(n)]
        self.march(cells, salt, float(T_salt_in_C), float(m_salt_kg_s))
        if show:
            self.report()
        return self.last

    # ---- results ----
    def summary_rows(self):
        d = self.last
        if d is None:
            return [("HX model", "tube-in-tube (not solved yet)")]
        fr, ac, gr, bd = d["dp_parts"]
        rows = [
            ("HX model", f"tube-in-tube, {self.arrangement}-flow: salt in annulus, sCO2 in inner tube"),
            ("Segments", f"{d['n_seg']} x {d['L']/d['n_seg']*1e3:.1f} mm  (salt, inner wall and sCO2 in each)"),
            ("Length (heated, tube-in-tube)", f"{d['L']:.3f} m"),
            ("Shape", (f"{self._geom['coils']} coils, racetrack R {self._geom['R']/INCH:.2f}\", "
                       f"{self._geom['bends']} x 180° bends ({self._geom['bend_fraction']*100:.0f} % of length curved)")
                      if self._geom else "straight"),
            ("Coil correction", (f"on {self._fc*100:.0f} % of the length ({self.coil_extent}); sCO2 "
                                 f"{'ON' if self._coil else 'OFF'}, salt {'ON' if self.salt_coil_correction else 'OFF'}, "
                                 f"sCO2 friction {'coil' if self.coil_friction else 'straight'}") if self._geom else "none"),
            ("Inner tube (sCO2 inside)", f"{self.inner_od_in:g}\" x {self.inner_wall_in:g}\"  "
                                          f"(OD {self.D_co*1e3:.2f} mm, ID {self.D_ci*1e3:.2f} mm)"),
            ("Outer tube", f"{self.outer_od_in:g}\" x {self.outer_wall_in:g}\"  (ID {self.D_si*1e3:.2f} mm)"),
            ("Annulus gap / hydraulic diameter / area",
             f"{self.Dh_s/2*1e3:.2f} mm / {self.Dh_s*1e3:.2f} mm / {self.A_s*1e6:.1f} mm²"),
            ("Salt flow / velocity / Re", f"{d['m_salt']:.3f} kg/s / {d['v_salt']:.2f} m/s / {d['Re_salt']:,.0f}"),
            ("sCO2 flow / velocity / Re", f"{self.mc:.4f} kg/s / {d['v_co2']:.2f} m/s / {d['Re_co2']:,.0f}"),
            ("sCO2 pressure in -> out", f"{d['P_co2_in']/1e6:.4f} -> {d['P_co2_out']/1e6:.4f} MPa  "
                                        f"({self.P_at} prescribed)"),
            ("sCO2 pressure drop", f"{d['dp_co2']/1e3:.2f} kPa  (friction {fr/1e3:.2f}, bends {bd/1e3:.2f}, "
                                   f"acceleration {ac/1e3:.2f}, gravity {gr/1e3:.2f})"),
            ("Salt in -> out", f"{d['T_salt_in']:.2f} -> {d['T_salt_out']:.2f} °C"),
            ("sCO2 in -> out", f"{d['T_co2_in']:.2f} -> {d['T_co2_out']:.2f} °C"),
            ("Heat to sCO2", f"{d['duty_W']:.0f} W"),
            ("Heat lost through outer tube + insulation", f"{d['loss_W']:.1f} W" if self.shell_loss else "not modelled"),
            ("LMTD / UA", f"{d['LMTD']:.1f} °C / {d['UA']:.2f} W/K"),
            ("Effectiveness", f"{d['eff']*100:.1f} %"),
            ("h salt (annulus) / h sCO2 (tube)", f"{d['h_salt']:.0f} / {d['h_co2']:.0f} W/m²-K"),
            ("Salt friction drop (annulus)", f"{d['dp_salt']/1e3:.3f} kPa"),
            ("Heat capacity: salt / inner wall / sCO2", f"{d['C_salt']/1e3:.2f} / {d['C_wall']/1e3:.2f} / "
                                                         f"{d['C_co2']/1e3:.3f} kJ/K"),
            ("Transit time: salt / sCO2", f"{d['t_salt']:.2f} s / {d['t_co2']:.2f} s"),
            ("Wall response time (per segment)", f"{d['tau_wall']:.2f} s"),
        ]
        return rows

    def plot(self):
        """Salt, wall and sCO2 temperature, and sCO2 pressure, along the HX (loop-drawing style)."""
        from common import engineering_plot
        engineering_plot(self._plot)()

    def _plot(self):
        import matplotlib.pyplot as plt
        from common import style_axes, style_legend
        d = self.last
        if d is None:
            print("Solve first.")
            return
        fig, (ax, ax2) = plt.subplots(2, 1, figsize=(11, 7.6), sharex=True,
                                      gridspec_kw={"height_ratios": [2.3, 1]})
        ax.plot(d["x_rel"], d["Ts_cells"], color="#d2691e", lw=3.2, label="salt (annulus)")
        ax.plot(d["x_rel"], d["Tw_cells"], color="0.3", lw=1.8, ls="--", label="inner tube wall")
        ax.plot(d["x_rel"], d["Tc_cells"], color="#1f4e9a", lw=3.2,
                label=f"sCO2 (inner tube, {'flows right to left' if self.arrangement == 'counter' else 'flows left to right'})")
        style_axes(ax, None, "temperature [°C]")
        style_legend(ax, loc="lower left")
        ax.set_title(f"TUBE-IN-TUBE HX: {d['duty_W']:.0f} W TO sCO2, {d['n_seg']} SEGMENTS")
        ax2.plot(d["x_rel"], d["P_cells"] / 1e6, color="#1f4e9a", lw=2.4)
        style_axes(ax2, "distance along the HX in the salt flow direction [m]", "sCO2 pressure [MPa]")
        ax2.ticklabel_format(axis="y", useOffset=False)
        fig.tight_layout()
        fig.canvas.draw()
        plt.show()

    def report(self, res=None):
        show_rows(self.summary_rows(), "HEAT EXCHANGER")
        self.plot()


# =============================================================
#  Helper
# =============================================================
def make_hx(hx):
    """Check the HX argument: an HX object or None."""
    if hx is None or hasattr(hx, "march"):
        return hx
    raise ValueError("hx must be TubeInTube(...) or None")
