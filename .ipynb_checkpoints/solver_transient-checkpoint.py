"""
solver_transient.py
===================
Transient (time-dependent) thermal solver for the UCF molten salt loop.

Method
    1-D finite volume ("method of lines"): the loop is the same set of ~5 cm cells as in the
    steady model (steady_state_solver._mesh). Each cell holds one or more temperature boxes (salt, wall, ...).
    Each box follows one ODE:

        C * dT/dt = heat in - heat out

    All box temperatures are kept in one vector y, so the whole model is  dy/dt = F(t, y).
    F is the function rhs(t, y). The time stepping is done by SciPy's implicit BDF solver
    (solve_ivp, method="BDF": variable order 1-5, variable step; Shampine and Reichelt 1997).

Build order (each step is checked before the next one is added)
    Step 1  integrate(): the BDF call with our settings, and check_one_box(): one box against the
            exact solution.                                                    (done)
    Step 2  HXTransient: the HX alone settles to the steady hx.py answer.    <- this version
    Step 3  whole loop: settles to steady_state_solver.solve_steady.
    Step 4  11/20 rig test, 12:10 to 13:30.
"""

import time
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import lil_matrix

from properties import HitecSalt
from common import INCH


# =============================================================
#  Solver settings (one place, so the paper and the code agree)
# =============================================================
RTOL = 1e-5        # relative error allowed in each step
ATOL = 1e-2        # absolute error allowed in each step [K]
MAX_STEP = 1.0     # largest time step [s]; the solver picks smaller steps when it needs them


def integrate(rhs, t_span, y0, t_eval=None, method="BDF", rtol=RTOL, atol=ATOL, max_step=MAX_STEP,
              jac_sparsity=None, events=None, args=()):
    """Run the implicit time solver on  dy/dt = rhs(t, y).

    rhs          : function rhs(t, y, *args) -> dy/dt, one value per box
    t_span       : (t_start, t_end) [s]
    y0           : start temperatures, one per box [°C]
    t_eval       : times at which to store the result [s] (None = the solver's own steps)
    method       : "BDF" (main solver) or "Radau" (cross-check); both are implicit
    jac_sparsity : which boxes affect which (makes the implicit step much faster for many boxes)
    events       : function(s) that stop or mark the run, e.g. salt reaching its freezing point
    Returns the SciPy result: sol.t (times), sol.y (temperatures, one row per box), sol.status.
    """
    sol = solve_ivp(rhs, t_span, np.asarray(y0, dtype=float), method=method, t_eval=t_eval,
                    rtol=rtol, atol=atol, max_step=max_step, jac_sparsity=jac_sparsity,
                    events=events, args=args)
    if sol.status < 0:
        raise RuntimeError(f"Time solver failed: {sol.message}")
    return sol


# =============================================================
#  Step 1 check: one box against the exact solution
# =============================================================
def one_box_exact(t, T0, T_inf, tau):
    """Exact answer for  dT/dt = (T_inf - T) / tau  with T(0) = T0."""
    return T_inf - (T_inf - T0) * np.exp(-np.asarray(t) / tau)


def check_one_box(C=20000.0, G=100.0, T0=200.0, T_inf=250.0, t_end=1000.0, method="BDF", verbose=True):
    """One box with heat capacity C [J/K], linked by conductance G [W/K] to a source at T_inf.
    Its time constant is tau = C/G. The solver result must match the exact answer.
    Default numbers = worked example 3.3 of the guide (tau = 200 s, step 200 -> 250 °C)."""
    tau = C / G

    def rhs(t, y):
        return [G * (T_inf - y[0]) / C]              # C dT/dt = G (T_inf - T)

    t_eval = np.linspace(0.0, t_end, 101)
    sol = integrate(rhs, (0.0, t_end), [T0], t_eval=t_eval, method=method)
    err = np.max(np.abs(sol.y[0] - one_box_exact(sol.t, T0, T_inf, tau)))
    ok = err < 0.01
    if verbose:
        T_tau = np.interp(tau, sol.t, sol.y[0])
        print(f"[{'PASS' if ok else 'FAIL'}] one box, {method}: tau = {tau:.0f} s, "
              f"T(tau) = {T_tau:.2f} °C (exact {one_box_exact(tau, T0, T_inf, tau):.2f}), "
              f"max error = {err:.2e} K, {sol.nfev} rhs calls")
    return ok, err, sol


def check_stiff_box(tau=0.02, t_end=4800.0, verbose=True):
    """A very fast box (tau = 0.02 s, like salt in one HX segment) over the full 80-min test.
    An implicit solver must finish with a modest number of steps; an explicit one would need
    roughly t_end / tau steps. Shows why the loop needs BDF."""
    T0, T_inf = 200.0, 250.0

    def rhs(t, y):
        return [(T_inf - y[0]) / tau]

    sol = integrate(rhs, (0.0, t_end), [T0], method="BDF")
    err = abs(sol.y[0, -1] - T_inf)
    ok = err < 0.01
    if verbose:
        print(f"[{'PASS' if ok else 'FAIL'}] stiff box, BDF: tau = {tau} s over {t_end:.0f} s, "
              f"{sol.t.size - 1} steps (explicit would need ~{t_end / tau:,.0f}), end error = {err:.1e} K")
    return ok, sol


# =============================================================
#  sCO2 property table (speed): the HX boxes call the sCO2 properties ~200 times per rhs call
# =============================================================
class CO2Table:
    """sCO2 properties on a fine (enthalpy, pressure) grid from CoolProp, with bilinear interpolation.
    Same call as properties.SCO2.state_hP:  T [°C], rho, cp, mu, k = table.state_hP(h, P).
    Enthalpy step dh = 250 J/kg (about 0.03 K at the cp peak near the pseudo-critical point)."""

    def __init__(self, co2, P_min, P_max, T_min, T_max, nP=9, dh=250.0):
        self.P0 = float(P_min)
        self.nP = max(1, int(nP)) if P_max > P_min else 1
        self.dP = (float(P_max) - self.P0) / (self.nP - 1) if self.nP > 1 else 1.0
        Ps = self.P0 + self.dP * np.arange(self.nP)
        self.h0 = min(co2.h_TP(T_min, P) for P in Ps)
        h1 = max(co2.h_TP(T_max, P) for P in Ps)
        self.dh = float(dh)
        hs = np.arange(self.h0, h1 + self.dh, self.dh)
        self.nh = hs.size
        self.tab = np.empty((5, self.nP, self.nh))
        for j, P in enumerate(Ps):
            for i, h in enumerate(hs):
                self.tab[:, j, i] = co2.state_hP(h, P)

    def state_hP_vec(self, h, P):
        """Same as state_hP for arrays of h [J/kg] and P [Pa]. Returns (T, rho, cp, mu, k) arrays."""
        x = (np.asarray(h, float) - self.h0) / self.dh
        i = np.clip(x.astype(int), 0, self.nh - 2)
        fx = np.clip(x - i, 0.0, 1.0)
        t = self.tab
        if self.nP == 1:
            return t[:, 0, i] * (1 - fx) + t[:, 0, i + 1] * fx
        yv = (np.asarray(P, float) - self.P0) / self.dP
        j = np.clip(yv.astype(int), 0, self.nP - 2)
        fy = np.clip(yv - j, 0.0, 1.0)
        return ((t[:, j, i] * (1 - fx) + t[:, j, i + 1] * fx) * (1 - fy)
                + (t[:, j + 1, i] * (1 - fx) + t[:, j + 1, i + 1] * fx) * fy)

    def state_hP(self, h, P):
        x = (h - self.h0) / self.dh
        i = min(max(int(x), 0), self.nh - 2)
        fx = min(max(x - i, 0.0), 1.0)
        if self.nP == 1:
            v = self.tab[:, 0, i] * (1 - fx) + self.tab[:, 0, i + 1] * fx
        else:
            yv = (P - self.P0) / self.dP
            j = min(max(int(yv), 0), self.nP - 2)
            fy = min(max(yv - j, 0.0), 1.0)
            t = self.tab
            v = ((t[:, j, i] * (1 - fx) + t[:, j, i + 1] * fx) * (1 - fy)
                 + (t[:, j + 1, i] * (1 - fx) + t[:, j + 1, i + 1] * fx) * fy)
        return v[0], v[1], v[2], v[3], v[4]


# =============================================================
#  Step 2: the heat exchanger alone (HXTransient)
# =============================================================
class HXTransient:
    """Transient model of the tube-in-tube HX (hx.TubeInTube), on the segments of its last steady solution.

    Each segment k has four boxes, each with one ODE:
        salt (annulus)  C_s dTs/dt = m cp (Ts_up - Ts) - G_sw (Ts - Tw) - G_so (Ts - To)
        inner wall      C_w dTw/dt = G_sw (Ts - Tw) - G_wc (Tw - Tc)
        outer wall      C_o dTo/dt = G_so (Ts - To) - U_sh (To - T_room)                  (new box)
        sCO2            M_c dhc/dt = m_c (hc_up - hc) + G_wc (Tw - Tc),   Tc = T(hc, P)
    G_sw, G_wc: the same correlations as the steady HX (hx.TubeInTube._conductances), every call.
    Salt -> room: the steady model uses one conductance Ue (salt -> outer wall -> insulation -> air).
    Here it is split at the outer wall: G_so (salt film + half the outer wall) and U_sh (the rest), with
    1/G_so + 1/U_sh = 1/Ue, so the steady state is exactly the same. G_so and U_sh are fixed at the
    steady values (the insulation dominates the loss).
    The sCO2 has its own (small) storage term: it keeps every box linked to its neighbours only, so
    the implicit solver works on a sparse (banded) Jacobian. The sCO2 pressure profile is fixed at
    the steady one.
    State vector y: per segment [Ts, Tw, To, hc], segment after segment (salt flow order).

    Inputs that can change with time: bc(t) -> dict with any of
        T_salt_in [°C], m_salt [kg/s], T_co2_in [°C], m_co2 [kg/s]     (missing keys keep the steady values)
    """

    NV = 4                                                   # boxes per segment

    def __init__(self, hx, salt=HitecSalt):
        if hx.last is None or getattr(hx, "seg", None) is None:
            raise RuntimeError("Run a steady HX solution first (HX.solve or solve_steady).")
        self.hx, self.salt = hx, salt
        seg, st, d = hx.seg, hx.state, hx.last
        self.n = len(seg["dx"])
        self.dx, self.Te = seg["dx"].copy(), seg["Te"].copy()
        self.P = st["P"].copy()
        self.steady = {"Ts": st["Ts"].copy(), "Tw": st["Tw"].copy(), "hc": st["hc"].copy()}
        self.bc0 = {"T_salt_in": d["T_salt_in"], "m_salt": d["m_salt"], "T_co2_in": hx.Tc_in, "m_co2": hx.mc}
        # outer tube (shell) cross-section
        D_so = hx.outer_od_in * INCH
        self.A_o = np.pi / 4 * (D_so ** 2 - hx.D_si ** 2)
        # split the steady salt -> room conductance Ue at the outer wall
        Ue = seg["Ue"].copy()
        self.G_so, self.U_sh = np.zeros(self.n), np.zeros(self.n)
        for k in range(self.n):
            if Ue[k] <= 0:
                continue
            h_s = hx._salt_h(salt, st["Ts"][k], d["m_salt"], st["Tw"][k])[0]   # annulus film (inner-wall Nu)
            k_o = float(hx.wall.k(st["Ts"][k]))
            R_so = 1 / (h_s * np.pi * hx.D_si * self.dx[k]) + np.log(D_so / hx.D_si) / (4 * np.pi * k_o * self.dx[k])
            R_tot = 1 / Ue[k]
            R_so = min(R_so, 0.5 * R_tot)
            self.G_so[k], self.U_sh[k] = 1 / R_so, 1 / (R_tot - R_so)
        self._h_in_cache = {}
        self.props = hx.co2                                   # sCO2 properties (use_table: faster)
        self.nfev = 0

    def use_table(self, P_min, P_max, T_min, T_max):
        """Use a pre-built sCO2 property table (CO2Table) instead of CoolProp in the boxes."""
        self.props = CO2Table(self.hx.co2, P_min, P_max, T_min, T_max)
        return self.props

    # ---- state vector ----
    def pack(self, Ts, Tw, To, hc):
        return np.column_stack([Ts, Tw, To, hc]).ravel()

    def unpack(self, y):
        y = np.asarray(y).reshape(self.n, self.NV)
        return y[:, 0], y[:, 1], y[:, 2], y[:, 3]

    def y0_steady(self):
        """Start state = the steady solution (outer wall at its steady balance)."""
        s = self.steady
        To = np.where(self.G_so > 0, (self.G_so * s["Ts"] + self.U_sh * self.Te) / np.maximum(self.G_so + self.U_sh, 1e-30),
                      s["Ts"])
        return self.pack(s["Ts"], s["Tw"], To, s["hc"])

    def jac_sparsity(self):
        """Each segment depends only on itself and its two neighbours."""
        N = self.n * self.NV
        S = lil_matrix((N, N), dtype=int)
        for k in range(self.n):
            r = slice(k * self.NV, (k + 1) * self.NV)
            c = slice(max(0, k - 1) * self.NV, min(self.n, k + 2) * self.NV)
            S[r, c] = 1
        return S.tocsr()

    def atol(self):
        """Absolute error limit per box: 0.01 K for temperatures, ~0.01 K worth of enthalpy for the sCO2."""
        return np.tile([ATOL, ATOL, ATOL, ATOL * 2000.0], self.n)

    def _h_in(self, T_co2_in, dP=0.0):
        P_in_end = (self.P[-1] if self.hx.arrangement == "counter" else self.P[0]) + dP
        key = (round(float(T_co2_in), 6), round(float(dP), 1))
        if key not in self._h_in_cache:
            if len(self._h_in_cache) > 5000:
                self._h_in_cache.clear()
            self._h_in_cache[key] = self.hx.co2.h_TP(T_co2_in, P_in_end)
        return self._h_in_cache[key]

    # ---- the ODEs: dy/dt = rhs(t, y) ----
    def rhs(self, t, y, bc=None):
        self.nfev += 1
        b = dict(self.bc0)
        if bc is not None:
            b.update(bc(t))
        return self.block_rates(y, b["T_salt_in"], b["m_salt"], b["T_co2_in"], b["m_co2"], b.get("dP_co2", 0.0))

    def block_rates(self, y, T_salt_in, m, T_co2_in, mc, dP=0.0):
        """dy/dt of the HX boxes (all segments at once). Same equations as block_rates_ref."""
        if not isinstance(self.props, CO2Table):
            return self.block_rates_ref(y, T_salt_in, m, T_co2_in, mc, dP)
        hx, salt, n, dx = self.hx, self.salt, self.n, self.dx
        m, mc = float(m), float(mc)
        Ts, Tw, To, hc = self.unpack(y)
        h_in = self._h_in(T_co2_in, dP)
        f = self.films(y, m, mc, dP)
        Tc, rho, G_sw, G_wc, cp_s = f["Tc"], f["rho"], f["G_sw"], f["G_wc"], f["cp_s"]
        Ts_up = np.concatenate(([T_salt_in], Ts[:-1]))
        h_up = np.concatenate((hc[1:], [h_in])) if hx.arrangement == "counter" else np.concatenate(([h_in], hc[:-1]))
        C_s = salt.rho(Ts) * hx.A_s * dx * cp_s
        C_w = hx.wall.rho(Tw) * hx.wall.cp(Tw) * hx.A_w * dx
        C_o = hx.wall.rho(To) * hx.wall.cp(To) * self.A_o * dx
        M_c = rho * hx.A_c * dx
        q_sw, q_wc = G_sw * (Ts - Tw), G_wc * (Tw - Tc)
        q_so, q_sh = self.G_so * (Ts - To), self.U_sh * (To - self.Te)
        out = np.empty((n, self.NV))
        out[:, 0] = (m * cp_s * (Ts_up - Ts) - q_sw - q_so) / C_s
        out[:, 1] = (q_sw - q_wc) / C_w
        out[:, 2] = (q_so - q_sh) / C_o
        out[:, 3] = (mc * (h_up - hc) + q_wc) / M_c
        return out.ravel()

    def films(self, y, m, mc, dP=0.0):
        """Film coefficients and conductances of all segments (vectorised, same correlations as hx.py).
        Also the salt-side surface temperature of the inner tube, T_surf: the coldest metal the salt touches."""
        from correlations import (nusselt, nusselt_annulus_inner, nusselt_coil, wall_factor_liquid,
                                  wall_factor_co2)
        hx, salt, dx = self.hx, self.salt, self.dx
        m, mc = max(float(m), 1e-9), float(mc)
        Ts, Tw, To, hc = self.unpack(y)
        P = self.P + dP
        Tc, rho, cpc, mu, kc = self.props.state_hP_vec(hc, P)
        # salt film at the inner tube (VDI G2, wall factor, coil ratio on the bends)
        cp_s, mu_s, k_s = salt.cp(Ts), salt.mu(Ts), salt.k(Ts)
        Re_s = m * hx.Dh_s / (hx.A_s * mu_s)
        Pr_s = cp_s * mu_s / k_s
        nu_s = nusselt_annulus_inner(Re_s, Pr_s, hx.a, hx.Dh_s / hx._L)
        Pr_w = salt.cp(Tw) * salt.mu(Tw) / salt.k(Tw)
        nu_s = nu_s * wall_factor_liquid(Pr_s, Pr_w)
        if hx.salt_coil_correction and hx._geom is not None and hx._fc > 0:
            dD = hx.Dh_s / hx._geom["D_coil"]
            r = nusselt_coil(Re_s, Pr_s, dD) / nusselt(Re_s, Pr_s, 0.0)
            nu_s = nu_s * ((1 - hx._fc) + hx._fc * r)
        h_s = nu_s * k_s / hx.Dh_s
        # sCO2 film (VDI G1 straight, VDI G3 on the coiled fraction, wall factor)
        Re_c = mc * hx.D_ci / (hx.A_c * mu)
        Pr_c = cpc * mu / kc
        nu_c = nusselt(Re_c, Pr_c, hx.D_ci / hx._L)
        if hx._coil is not None:
            fb = hx._fc
            nu_c = (1 - fb) * nu_c + fb * nusselt_coil(Re_c, Pr_c, hx.D_ci / hx._coil["D_coil"])
        nu_c = nu_c * wall_factor_co2(Tc, Tw)
        h_c = nu_c * kc / hx.D_ci
        R_w = np.log(hx.D_co / hx.D_ci) / (2 * np.pi * hx.wall.k(Tw) * dx)
        G_sw = 1.0 / (1.0 / (h_s * np.pi * hx.D_co * dx) + 0.5 * R_w)
        G_wc = 1.0 / (0.5 * R_w + 1.0 / (h_c * np.pi * hx.D_ci * dx))
        T_surf = Ts - G_sw * (Ts - Tw) / (h_s * np.pi * hx.D_co * dx)        # salt side of the inner tube
        return {"Tc": Tc, "rho": rho, "cp_s": cp_s, "h_s": h_s, "h_c": h_c, "G_sw": G_sw, "G_wc": G_wc,
                "T_surf": T_surf, "Re_s": Re_s, "Re_c": Re_c}

    def block_rates_ref(self, y, T_salt_in, m, T_co2_in, mc, dP=0.0):
        """Reference version, one segment at a time with the steady HX functions (for checking).
        dy/dt of the HX boxes for the given salt inlet T [°C] and flow [kg/s], sCO2 inlet T [°C] and
        flow [kg/s], and a shift dP [Pa] of the whole sCO2 pressure profile (measured minus steady)."""
        hx, salt, n = self.hx, self.salt, self.n
        m, mc = float(m), float(mc)
        Ts, Tw, To, hc = self.unpack(y)
        P = self.P + dP
        h_in = self._h_in(T_co2_in, dP)
        counter = hx.arrangement == "counter"
        out = np.empty((n, self.NV))
        mc_save, hx.mc = hx.mc, mc                               # sCO2 Re uses hx.mc
        try:
            for k in range(n):
                Tc, rho, cpc, mu, kc = self.props.state_hP(hc[k], P[k])
                G_sw, G_wc = hx._conductances(hx.seg, k, salt, Ts[k], Tw[k], rho, cpc, mu, kc, m, Tc)[:2]
                Ts_up = T_salt_in if k == 0 else Ts[k - 1]
                if counter:
                    h_up = h_in if k == n - 1 else hc[k + 1]
                else:
                    h_up = h_in if k == 0 else hc[k - 1]
                cp_s = float(salt.cp(Ts[k]))
                C_s = float(salt.rho(Ts[k])) * hx.A_s * self.dx[k] * cp_s
                C_w = float(hx.wall.rho(Tw[k])) * float(hx.wall.cp(Tw[k])) * hx.A_w * self.dx[k]
                C_o = float(hx.wall.rho(To[k])) * float(hx.wall.cp(To[k])) * self.A_o * self.dx[k]
                M_c = rho * hx.A_c * self.dx[k]
                q_sw, q_wc = G_sw * (Ts[k] - Tw[k]), G_wc * (Tw[k] - Tc)
                q_so, q_sh = self.G_so[k] * (Ts[k] - To[k]), self.U_sh[k] * (To[k] - self.Te[k])
                out[k, 0] = (m * cp_s * (Ts_up - Ts[k]) - q_sw - q_so) / C_s
                out[k, 1] = (q_sw - q_wc) / C_w
                out[k, 2] = (q_so - q_sh) / C_o
                out[k, 3] = (mc * (h_up - hc[k]) + q_wc) / M_c
        finally:
            hx.mc = mc_save
        return out.ravel()

    # ---- run ----
    def run(self, t_end, y0=None, bc=None, t_eval=None, method="BDF", max_step=MAX_STEP, events=None):
        """Integrate from t = 0 to t_end [s]. y0 = None starts from the steady solution."""
        y0 = self.y0_steady() if y0 is None else y0
        self.nfev = 0
        t0 = time.perf_counter()
        sol = solve_ivp(self.rhs, (0.0, t_end), y0, method=method, t_eval=t_eval, rtol=RTOL, atol=self.atol(),
                        max_step=max_step, jac_sparsity=self.jac_sparsity() if method in ("BDF", "Radau") else None,
                        events=events, args=(bc,))
        if sol.status < 0:
            raise RuntimeError(f"Time solver failed: {sol.message}")
        sol.wall_time = time.perf_counter() - t0
        return sol

    def outlets(self, y, dP=0.0):
        """Salt outlet T [°C] and sCO2 outlet T [°C] for one state vector."""
        Ts, Tw, To, hc = self.unpack(y)
        k_out = 0 if self.hx.arrangement == "counter" else self.n - 1
        Tc_out = self.hx.co2.state_hP(hc[k_out], self.P[k_out] + dP)[0]
        return float(Ts[-1]), float(Tc_out)


def check_hx_steady(hx, T_salt_in_C, m_salt_kg_s, length_m, coil=None, salt=HitecSalt, verbose=True, **solve_kw):
    """Step 2 check. Solve the HX steady (hx.py), then:
      a) the transient rates at the steady state are ~0;
      b) started at the steady state, the transient stays there (10 min);
      c) started from a different state (salt and walls 20 K colder, sCO2 at its inlet state), it settles
         back to the steady answer (30 min).
    Returns (all_ok, details)."""
    hx.solve(T_salt_in_C, m_salt_kg_s, length_m, salt=salt, coil=coil, show=False, **solve_kw)
    tr = HXTransient(hx, salt)
    tr.use_table(tr.P.min() - 0.5e6, tr.P.max() + 0.5e6, 15.0, float(T_salt_in_C) + 60.0)
    y_ss = tr.y0_steady()
    Ts_ss, Tw_ss, To_ss, hc_ss = tr.unpack(y_ss)
    Tsout_ss, Tcout_ss = tr.outlets(y_ss)

    # a) rates at the steady state
    r = tr.rhs(0.0, y_ss).reshape(tr.n, tr.NV)
    cp_c = np.array([hx.co2.state_hP(h, p)[2] for h, p in zip(hc_ss, tr.P)])
    rate_max = max(np.abs(r[:, :3]).max(), np.abs(r[:, 3] / cp_c).max())

    # b) stays at the steady state
    sol_b = tr.run(600.0, y0=y_ss)
    drift = np.abs(sol_b.y[:, -1] - y_ss).reshape(tr.n, tr.NV)[:, :3].max()

    # c) settles back from a disturbed state
    Ts0, Tw0, To0 = Ts_ss - 20.0, Tw_ss - 20.0, To_ss - 20.0
    hc0 = np.full(tr.n, tr._h_in(hx.Tc_in))
    sol_c = tr.run(1800.0, y0=tr.pack(Ts0, Tw0, To0, hc0))
    Ts_c, Tw_c, To_c, hc_c = tr.unpack(sol_c.y[:, -1])
    Tsout_c, Tcout_c = tr.outlets(sol_c.y[:, -1])
    dev = max(np.abs(Ts_c - Ts_ss).max(), np.abs(Tw_c - Tw_ss).max(), np.abs(To_c - To_ss).max())

    ok_a, ok_b, ok_c = rate_max < 0.01, drift < 0.05, dev < 0.1 and abs(Tcout_c - Tcout_ss) < 0.1
    if verbose:
        print(f"HX transient: {tr.n} segments x {tr.NV} boxes = {tr.n * tr.NV} ODEs")
        print(f"  steady (hx.py): salt {T_salt_in_C:.2f} -> {Tsout_ss:.2f} °C, sCO2 {hx.Tc_in:.2f} -> {Tcout_ss:.2f} °C")
        print(f"[{'PASS' if ok_a else 'FAIL'}] a) rates at the steady state: max |dT/dt| = {rate_max:.1e} K/s")
        print(f"[{'PASS' if ok_b else 'FAIL'}] b) start at steady, 10 min: max drift = {drift:.3f} K "
              f"({sol_b.t.size - 1} steps, {sol_b.wall_time:.0f} s)")
        print(f"[{'PASS' if ok_c else 'FAIL'}] c) start 20 K colder, 30 min: max difference from steady = {dev:.3f} K, "
              f"sCO2 out {Tcout_c:.2f} vs {Tcout_ss:.2f} °C, salt out {Tsout_c:.2f} vs {Tsout_ss:.2f} °C "
              f"({sol_c.t.size - 1} steps, {sol_c.wall_time:.0f} s)")
    return ok_a and ok_b and ok_c, {"tr": tr, "sol_b": sol_b, "sol_c": sol_c, "rate_max": rate_max,
                                    "drift": drift, "dev": dev}


# =============================================================
#  Step 3: the whole loop (LoopTransient)
# =============================================================
class LoopTransient:
    """Transient model of the whole loop on the cells of a steady solution (solve_steady, same HX object).

    Loop pipe cell i (two boxes):
        salt  C_s dTs/dt = m cp (Ts_up - Ts) - hA (Ts - Tw)
        wall  C_w dTw/dt = hA (Ts - Tw) + q_tape - U_ins dx (Tw - T_room)
        hA (salt film + wall conduction) and U_ins (insulation + air): the same functions as the steady model
        (salt_wall_hA, insulation_U). The wall box is the outer wall, as in steady_state_solver._cell.
    HX cells: HXTransient (four boxes per HX segment).
    Tank: either given (inlet temperature from bc, e.g. the measured bath temperature) or one well-mixed box
        M cp dT_tank/dt = m cp (T_return - T_tank) + Q_heater - Q_tank_loss         (tank_model=True)
    Salt flow: from the pump curve and the loop losses + buoyancy (steady_state_solver._flow_from_pump),
        re-solved with the current temperatures at the start of every chunk of time (quasi-steady flow).

    bc(t) -> dict with any of: T_tank [°C] (given tank), hz [Hz], T_co2_in [°C], m_co2 [kg/s],
             dP_co2 [Pa] (shift of the sCO2 pressure from the steady value), Q_heater [W] (tank model)
    """

    def __init__(self, res, salt=None, tank_model=False, tank_loss_W=0.0, co2_table=True, dP_range=1.0e6,
                 k_ins=None, h_out=10.0):
        from steady_state_solver import _flow_from_pump
        self._flow_from_pump = _flow_from_pump
        self.res, self.loop, self.cells = res, res["loop"], res["cells"]
        self.salt = salt if salt is not None else self.loop.salt
        self.hx = res["hx"]
        self.tank_model, self.tank_loss_W = tank_model, float(tank_loss_W)
        cells = self.cells
        self.is_hx = np.array([c["is_hx"] for c in cells])
        self.i_hx = np.where(self.is_hx)[0]
        self.i_pipe = np.where(~self.is_hx)[0]
        self.hxt = HXTransient(self.hx, self.salt) if self.i_hx.size else None
        if self.hxt is not None and co2_table:                # sCO2 table: steady P +- dP_range, room T to salt T + 60
            P = self.hxt.P
            self.hxt.use_table(P.min() - dP_range, P.max() + dP_range, 15.0,
                               float(np.max(res["T_out"])) + 60.0)
        # ---- state vector layout: in flow order, pipe cell = 2 boxes, HX block = 4 per segment, tank last ----
        self.slot, pos = {}, 0
        for i, c in enumerate(cells):
            if c["is_hx"]:
                if i == self.i_hx[0]:
                    self.slot["hx"] = (pos, pos + self.hxt.n * HXTransient.NV)
                    pos += self.hxt.n * HXTransient.NV
                continue
            self.slot[i] = pos
            pos += 2
        self.i_tank = pos if tank_model else None
        self.N = pos + (1 if tank_model else 0)
        # fixed cell data
        self.Cw_geo = np.array([np.pi / 4 * ((c["D"] + 2 * c["wall_t"]) ** 2 - c["D"] ** 2) * c["dx"] for c in cells])
        self.m = float(res["m"])
        self.hz0 = res.get("hz")
        self.T_tank0 = float(res["T_tank"])
        self.M_tank = (float(self.loop.tank_salt_volume) * float(self.salt.rho(self.T_tank0))
                       if tank_model and getattr(self.loop, "tank_salt_volume", None) else None)
        if tank_model and not self.M_tank:
            raise ValueError("tank_model=True needs the tank salt volume (loop.tank_salt_volume).")
        self.bc0 = {"T_tank": self.T_tank0, "hz": self.hz0, "T_co2_in": self.hx.Tc_in if self.hx else None,
                    "m_co2": self.hx.mc if self.hx else None, "dP_co2": 0.0, "Q_heater": 0.0}
        # pipe-cell arrays (vectorised rhs)
        from correlations import k_temp_mat
        self.k_ins = k_temp_mat if k_ins is None else k_ins
        self.h_out = float(h_out)
        P_ = [cells[i] for i in self.i_pipe]
        self.p_D = np.array([c["D"] for c in P_]); self.p_t = np.array([c["wall_t"] for c in P_])
        self.p_dx = np.array([c["dx"] for c in P_]); self.p_A = np.array([c["A"] for c in P_])
        self.p_dl = np.array([c["D"] / c["L_loop"] for c in P_]); self.p_q = np.array([c["q_W"] for c in P_])
        self.p_Te = np.array([c["T_ext"] for c in P_])
        self.p_ins = np.array([self.loop.segments[c["seg"]].ins_t for c in P_])
        self.p_Cw = self.Cw_geo[self.i_pipe]
        walls = {id(c["wall"]) for c in P_}
        self.p_wall = P_[0]["wall"] if len(walls) == 1 else None
        self.p_sl = np.array([self.slot[i] for i in self.i_pipe])
        # what feeds each pipe cell / the HX: index in y of the upstream salt box (-1 = tank)
        up, prev = [], (self.i_tank if tank_model else -1)
        self.hx_up = None
        for i, c in enumerate(cells):
            if c["is_hx"]:
                if i == self.i_hx[0]:
                    self.hx_up = prev
                    prev = self.slot["hx"][1] - HXTransient.NV
                continue
            up.append(prev)
            prev = self.slot[i]
        self.p_up = np.array(up)
        self.ret = prev                                       # salt box returning to the tank
        self.nfev = 0

    def _U_ins(self, Tw):
        """Insulation + air conductance per metre [W/m-K] for all pipe cells (as correlations.insulation_U)."""
        r1 = self.p_D / 2 + self.p_t
        r2 = r1 + self.p_ins
        lr = np.log(r2 / r1)
        if not callable(self.k_ins):
            return 2 * np.pi / (lr / self.k_ins + 1.0 / (self.h_out * r2))
        Tsurf = self.p_Te.copy()
        for _ in range(6):
            k = self.k_ins(0.5 * (Tw + Tsurf))
            U = 2 * np.pi / (lr / k + 1.0 / (self.h_out * r2))
            Tsurf = self.p_Te + U * (Tw - self.p_Te) / (self.h_out * 2 * np.pi * r2)
        return U

    def _salt_wall_hA(self, Ts, Tw_inner, m):
        """Salt film + wall conduction for all pipe cells (as correlations.salt_wall_hA). Returns (hA, h)."""
        from correlations import nusselt, wall_factor_liquid
        salt, D = self.salt, self.p_D
        cp, mu, k = salt.cp(Ts), salt.mu(Ts), salt.k(Ts)
        Re = 4.0 * m / (np.pi * D * mu)
        Pr = cp * mu / k
        h = nusselt(Re, Pr, self.p_dl) * k / D
        if Tw_inner is not None:
            h = h * wall_factor_liquid(Pr, salt.cp(Tw_inner) * salt.mu(Tw_inner) / salt.k(Tw_inner))
        k_w = self.p_wall.k(Ts)
        UA_w = 2 * np.pi * k_w * self.p_dx / np.log((D / 2 + self.p_t) / (D / 2))
        hA = 1.0 / (1.0 / (h * np.pi * D * self.p_dx) + 1.0 / UA_w)
        return hA, h

    # ---- start state = the steady solution ----
    def y0_steady(self):
        y = np.empty(self.N)
        r = self.res
        for i in self.i_pipe:
            y[self.slot[i]] = r["T_out"][i]                   # salt box = the cell's outlet node (upwind)
            y[self.slot[i] + 1] = r["Tw"][i]
        if self.hxt is not None:
            a, b = self.slot["hx"]
            y[a:b] = self.hxt.y0_steady()
        if self.tank_model:
            y[self.i_tank] = self.T_tank0
        return y

    def jac_sparsity(self):
        """Pipe boxes depend on the cell upstream; HX blocks are banded; the tank links the ends."""
        S = lil_matrix((self.N, self.N), dtype=int)
        prev = self.i_tank                                    # what feeds the first cell (None = given tank)
        for i, c in enumerate(self.cells):
            if c["is_hx"]:
                if i != self.i_hx[0]:
                    continue
                a, b = self.slot["hx"]
                Sh = self.hxt.jac_sparsity().tolil()
                S[a:b, a:b] = Sh
                if prev is not None:
                    S[a, prev] = 1                            # first HX salt box <- upstream salt
                prev = b - HXTransient.NV                     # last HX segment's salt box
                continue
            s = self.slot[i]
            S[s:s + 2, s:s + 2] = 1
            if prev is not None:
                S[s, prev] = 1
            prev = s
        if self.tank_model:
            S[self.i_tank, self.i_tank] = 1
            S[self.i_tank, prev] = 1
        return S.tocsr()

    def atol(self):
        a = np.full(self.N, ATOL)
        if self.hxt is not None:
            s0, s1 = self.slot["hx"]
            a[s0:s1] = self.hxt.atol()
        return a

    # ---- salt temperature per loop cell (for the flow solve and results) ----
    def cell_T(self, y):
        T = np.empty(len(self.cells))
        for i in self.i_pipe:
            T[i] = y[self.slot[i]]
        if self.hxt is not None:
            a, b = self.slot["hx"]
            Ts = self.hxt.unpack(y[a:b])[0]
            seg_cell = self.hx.seg["cell"]
            for j, i in enumerate(self.i_hx):
                T[i] = Ts[seg_cell == j][-1]                  # salt leaving that loop cell
        return T

    def update_flow(self, y, hz, T_tank):
        """Quasi-steady salt flow [kg/s] at pump speed hz with the current temperatures."""
        if hz is None:
            return self.m
        if hz <= 0:
            self.m = 0.0
            return self.m
        N = float(self.loop.pump.hz_to_rpm(hz))
        m, _ = self._flow_from_pump(self.loop, self.cells, self.cell_T(y), T_tank, N)
        self.m = max(float(m), 0.0)
        return self.m

    # ---- the ODEs ----
    def rhs(self, t, y, bc=None):
        """dy/dt for all boxes (vectorised). Same equations as rhs_ref."""
        if self.p_wall is None:
            return self.rhs_ref(t, y, bc)
        self.nfev += 1
        b = dict(self.bc0)
        if bc is not None:
            b.update({k: v for k, v in bc(t).items() if v is not None})
        salt, m = self.salt, max(self.m, 1e-9)
        dy = np.zeros(self.N)
        T_tank = y[self.i_tank] if self.tank_model else float(b["T_tank"])
        yy = np.append(y, T_tank)                             # index -1 -> tank temperature
        # pipe cells
        s = self.p_sl
        Ts, Tw = y[s], y[s + 1]
        T_up = yy[self.p_up]
        hA0, h0 = self._salt_wall_hA(Ts, None, m)
        T_iw = Ts + hA0 * (Tw - Ts) / (h0 * np.pi * self.p_D * self.p_dx)
        hA, _ = self._salt_wall_hA(Ts, T_iw, m)
        Ue = self._U_ins(Tw) * self.p_dx
        cp = salt.cp(Ts)
        C_s = salt.rho(Ts) * self.p_A * self.p_dx * cp
        C_w = self.p_wall.rho(Tw) * self.p_wall.cp(Tw) * self.p_Cw
        q_sw = hA * (Ts - Tw)
        dy[s] = (m * cp * (T_up - Ts) - q_sw) / C_s
        dy[s + 1] = (q_sw + self.p_q - Ue * (Tw - self.p_Te)) / C_w
        # heat exchanger
        if self.hxt is not None:
            a, e = self.slot["hx"]
            dy[a:e] = self.hxt.block_rates(y[a:e], yy[self.hx_up], m, b["T_co2_in"], b["m_co2"], b.get("dP_co2", 0.0))
        # tank
        if self.tank_model:
            Tt = y[self.i_tank]
            cpt = float(salt.cp(Tt))
            dy[self.i_tank] = ((m * cpt * (y[self.ret] - Tt) + float(b.get("Q_heater", 0.0)) - self.tank_loss_W)
                               / (self.M_tank * cpt))
        return dy

    def rhs_ref(self, t, y, bc=None):
        """Reference version, one cell at a time with the steady-model functions (for checking)."""
        from correlations import salt_wall_hA
        self.nfev += 1
        b = dict(self.bc0)
        if bc is not None:
            b.update({k: v for k, v in bc(t).items() if v is not None})
        salt, m = self.salt, max(self.m, 1e-9)
        dy = np.zeros(self.N)
        T_up = y[self.i_tank] if self.tank_model else float(b["T_tank"])
        for i, c in enumerate(self.cells):
            if c["is_hx"]:
                if i != self.i_hx[0]:
                    continue
                a, e = self.slot["hx"]
                dy[a:e] = self.hxt.block_rates_ref(y[a:e], T_up, m, b["T_co2_in"], b["m_co2"], b.get("dP_co2", 0.0))
                T_up = y[e - HXTransient.NV]
                continue
            s = self.slot[i]
            Ts, Tw = y[s], y[s + 1]
            d_l = c["D"] / c["L_loop"]
            hA0, h0 = salt_wall_hA(salt, Ts, m, c["D"], c["wall_t"], c["dx"], c["wall"], d_l=d_l)
            T_iw = Ts + hA0 * (Tw - Ts) / (h0 * np.pi * c["D"] * c["dx"])       # inner wall, for (Pr/Pr_w)^0.11
            hA, _ = salt_wall_hA(salt, Ts, m, c["D"], c["wall_t"], c["dx"], c["wall"], d_l=d_l, Tw=T_iw)
            Ue = c["U_fun"](Tw) * c["dx"]
            cp = float(salt.cp(Ts))
            C_s = float(salt.rho(Ts)) * c["A"] * c["dx"] * cp
            C_w = float(c["wall"].rho(Tw)) * float(c["wall"].cp(Tw)) * self.Cw_geo[i]
            q_sw = hA * (Ts - Tw)
            dy[s] = (m * cp * (T_up - Ts) - q_sw) / C_s
            dy[s + 1] = (q_sw + c["q_W"] - Ue * (Tw - c["T_ext"])) / C_w
            T_up = Ts
        if self.tank_model:
            Tt = y[self.i_tank]
            cp = float(salt.cp(Tt))
            dy[self.i_tank] = (m * cp * (T_up - Tt) + float(b.get("Q_heater", 0.0)) - self.tank_loss_W) / (self.M_tank * cp)
        return dy

    # ---- run in chunks: the flow is re-solved at the start of each chunk ----
    def run(self, t_end, y0=None, bc=None, dt_out=1.0, chunk=1.0, chunk_fast=1.0, fast=None,
            method="BDF", max_step=MAX_STEP, verbose=True):
        """Integrate from t = 0 to t_end [s]. Results every dt_out seconds.
        chunk: flow update interval [s]; chunk_fast is used while fast(t) is True (e.g. during a pump trip).
        Returns a dict of time histories."""
        y = self.y0_steady() if y0 is None else np.asarray(y0, float).copy()
        S, atol = self.jac_sparsity(), self.atol()
        t_out = np.arange(0.0, t_end + 1e-9, dt_out)
        Y, M = [y.copy()], [self.m]
        t, k_out, self.nfev = 0.0, 1, 0
        wall0 = time.perf_counter()
        b0 = dict(self.bc0)
        while t < t_end - 1e-9:
            b = dict(b0)
            if bc is not None:
                b.update({k: v for k, v in bc(t).items() if v is not None})
            T_tank = y[self.i_tank] if self.tank_model else float(b["T_tank"])
            self.update_flow(y, b.get("hz"), T_tank)
            dt = chunk_fast if (fast is not None and fast(t)) else chunk
            t1 = min(t + dt, t_end)
            sol = solve_ivp(self.rhs, (t, t1), y, method=method, rtol=RTOL, atol=atol, max_step=max_step,
                            jac_sparsity=S, args=(bc,), dense_output=True)
            if sol.status < 0:
                raise RuntimeError(f"Time solver failed at t = {t:.1f} s: {sol.message}")
            while k_out < t_out.size and t_out[k_out] <= t1 + 1e-9:
                Y.append(sol.sol(t_out[k_out]))
                M.append(self.m)
                k_out += 1
            y, t = sol.y[:, -1], t1
            if verbose and int(t) % 600 < dt and t > 0:
                print(f"  t = {t:6.0f} s of {t_end:.0f} s, salt flow {self.m:.3f} kg/s, "
                      f"{time.perf_counter() - wall0:.0f} s elapsed")
        return self.results(t_out[:len(Y)], np.array(Y).T, np.array(M), bc, time.perf_counter() - wall0)

    def results(self, t, Y, M, bc=None, wall_time=None):
        """Time histories: salt T per loop cell, model thermocouples, HX outlets, flow."""
        nt = t.size
        T_cells = np.array([self.cell_T(Y[:, k]) for k in range(nt)]).T
        out = {"t": t, "y": Y, "m_salt": M, "T_cells": T_cells, "wall_time": wall_time, "nfev": self.nfev}
        seg = np.array([c["seg"] for c in self.cells])
        for p in self.loop.points:
            if p.get("type") != "thermocouple":
                continue
            j = p["segment"]
            if j < 0:
                out[p["name"]] = (Y[self.i_tank] if self.tank_model else
                                  np.array([(bc(tk) if bc else {}).get("T_tank", self.T_tank0) for tk in t]))
            else:
                out[p["name"]] = T_cells[np.where(seg == j)[0][-1]]
        if self.hxt is not None:
            a, e = self.slot["hx"]
            dPs = [(bc(tk) if bc else {}).get("dP_co2", 0.0) or 0.0 for tk in t]
            o = np.array([self.hxt.outlets(Y[a:e, k], dP) for k, dP in zip(range(nt), dPs)])
            out["T_salt_hx_out"], out["T_co2_out"] = o[:, 0], o[:, 1]
            Ts = Y[a:e:HXTransient.NV]                         # HX salt boxes
            Tw = Y[a + 1:e:HXTransient.NV]                     # HX inner wall boxes (mid-wall)
            out["T_hx_min_salt"], out["T_hx_min_wall"] = Ts.min(axis=0), Tw.min(axis=0)
            T_surf = []
            for k in range(nt):
                bk = dict(self.bc0)
                if bc is not None:
                    bk.update({kk: v for kk, v in bc(t[k]).items() if v is not None})
                f = self.hxt.films(Y[a:e, k], max(M[k], 1e-9), bk["m_co2"], bk.get("dP_co2", 0.0) or 0.0)
                T_surf.append(f["T_surf"])
            T_surf = np.array(T_surf).T                        # (segments, times)
            out["T_hx_surf"] = T_surf
            out["T_hx_min_surf"] = T_surf.min(axis=0)
            out["x_hx"] = np.cumsum(self.hxt.dx) - 0.5 * self.hxt.dx
        if self.tank_model:
            out["T_tank"] = Y[self.i_tank]
        return out


def check_loop_steady(res, k_ins=None, h_out=10.0, verbose=True, t_check=600.0):
    """Step 3 check: started at the steady loop solution (fixed tank T, constant inputs), the transient
    loop must stay there. Reports the largest change of any salt cell and of the sCO2 outlet.
    k_ins, h_out: the insulation inputs used for the steady solve (Cell 2)."""
    lt = LoopTransient(res, k_ins=k_ins, h_out=h_out)
    y_t = lt.y0_steady() + np.random.default_rng(0).normal(0, 0.5, lt.N) * np.tile([1.0], lt.N)
    d_ref = lt.rhs_ref(0.0, y_t)
    d_vec = lt.rhs(0.0, y_t)
    rel = float(np.max(np.abs(d_vec - d_ref) / (np.abs(d_ref) + 1e-6)))
    ok_v = rel < 1e-6
    y0 = lt.y0_steady()
    r = lt.run(t_check, y0=y0, dt_out=t_check / 10, verbose=False)
    dT_cells = float(np.abs(r["T_cells"][:, -1] - r["T_cells"][:, 0]).max())
    dT_co2 = float(abs(r["T_co2_out"][-1] - r["T_co2_out"][0])) if "T_co2_out" in r else 0.0
    dm = abs(r["m_salt"][-1] - res["m"]) / res["m"]
    ok_s = dT_cells < 0.1 and dT_co2 < 0.1 and dm < 1e-3
    # disturbed start: every salt and wall box 20 K colder (sCO2 at its inlet state); must settle back
    y_c = y0.copy()
    for i in lt.i_pipe:
        y_c[lt.slot[i]:lt.slot[i] + 2] -= 20.0
    if lt.hxt is not None:
        a, e = lt.slot["hx"]
        blk = y_c[a:e].reshape(lt.hxt.n, HXTransient.NV)
        blk[:, :3] -= 20.0
        blk[:, 3] = lt.hxt._h_in(lt.hx.Tc_in)
        y_c[a:e] = blk.ravel()
    lt2 = LoopTransient(res, k_ins=k_ins, h_out=h_out)
    r2 = lt2.run(3600.0, y0=y_c, dt_out=600.0, verbose=False)
    dev = float(np.abs(r2["T_cells"][:, -1] - r["T_cells"][:, 0]).max())
    dev_co2 = float(abs(r2["T_co2_out"][-1] - r["T_co2_out"][0])) if "T_co2_out" in r2 else 0.0
    ok_c = dev < 0.1 and dev_co2 < 0.1
    ok = ok_v and ok_s and ok_c
    if verbose:
        print(f"Loop transient: {len(lt.i_pipe)} pipe cells + {lt.hxt.n if lt.hxt else 0} HX segments = {lt.N} ODEs")
        print(f"[{'PASS' if ok_v else 'FAIL'}] fast (array) equations = cell-by-cell equations: "
              f"max relative difference {rel:.1e}")
        print(f"[{'PASS' if ok_s else 'FAIL'}] start at steady, {t_check / 60:.0f} min: max salt change {dT_cells:.3f} K, "
              f"sCO2 outlet change {dT_co2:.3f} K, flow change {100 * dm:.3f} % "
              f"({r['wall_time']:.0f} s, {r['nfev']} rhs calls)")
        print(f"[{'PASS' if ok_c else 'FAIL'}] start 20 K colder, 60 min: max difference from steady {dev:.3f} K, "
              f"sCO2 outlet {dev_co2:.3f} K ({r2['wall_time']:.0f} s, {r2['nfev']} rhs calls)")
    return ok, lt, r


# =============================================================
#  Step 4: boundary conditions from the rig loggers (11/20 test)
# =============================================================
def rig_boundary(salt_csv, sco2_csv, t_start, t_end, cols, smooth_s=60.0):
    """Measured inputs as functions of time, t = 0 at t_start.
    cols: {"T_tank": salt-file column, "T_co2_in": salt-file column, "m_co2_kg_min": sCO2-file column,
           "P_co2_bar": sCO2-file column}.  t_start, t_end: "YYYY-MM-DD HH:MM" (local time).
    Returns (bc_fun(P_set_Pa) -> bc(t), data dict with the measured series (for plots))."""
    import pandas as pd
    from compare import read_logger
    s, c = read_logger(salt_csv), read_logger(sco2_csv)
    t0, t1 = pd.Timestamp(t_start), pd.Timestamp(t_end)
    pad = pd.Timedelta(seconds=2 * smooth_s)

    def series(d, col):
        w = d[(d["time"] >= t0 - pad) & (d["time"] <= t1 + pad)][["time", col]].dropna()
        w = w.groupby("time", as_index=False).mean().set_index("time")[col]
        w = w.rolling(f"{int(smooth_s)}s", center=True).mean()
        tt = (w.index - t0).total_seconds().to_numpy()
        return tt, w.to_numpy(dtype=float)

    data = {k: series(s if k in ("T_tank", "T_co2_in") else c, v) for k, v in cols.items()}

    def make_bc(P_set_Pa):
        tT, vT = data["T_tank"]
        tC, vC = data["T_co2_in"]
        tM, vM = data["m_co2_kg_min"]
        tP, vP = data["P_co2_bar"]

        def bc(t):
            return {"T_tank": float(np.interp(t, tT, vT)), "T_co2_in": float(np.interp(t, tC, vC)),
                    "m_co2": float(np.interp(t, tM, vM)) / 60.0,
                    "dP_co2": float(np.interp(t, tP, vP)) * 1e5 - P_set_Pa}
        return bc
    return make_bc, data


def measured_tc(salt_csv, t_start, t_end, cols, smooth_s=10.0):
    """Measured rig thermocouples (t = 0 at t_start): {name: (t [s], T [°C])}."""
    import pandas as pd
    from compare import read_logger
    s = read_logger(salt_csv)
    t0, t1 = pd.Timestamp(t_start), pd.Timestamp(t_end)
    w = s[(s["time"] >= t0) & (s["time"] <= t1)]
    out = {}
    for name, col in cols.items():
        v = w[["time", col]].dropna().groupby("time", as_index=False).mean().set_index("time")[col]
        v = v.rolling(f"{int(smooth_s)}s", center=True).mean()
        out[name] = ((v.index - t0).total_seconds().to_numpy(), v.to_numpy(dtype=float))
    return out


def compare_metrics(r, meas, pairs):
    """RMSE and max error per sensor. pairs: {label: (model key in r, measured name in meas)}."""
    rows = []
    for label, (km, kd) in pairs.items():
        td, Td = meas[kd]
        Tm = np.interp(td, r["t"], r[km])
        ok = (td >= r["t"][0]) & (td <= r["t"][-1]) & np.isfinite(Td)
        e = Tm[ok] - Td[ok]
        rows.append({"sensor": label, "RMSE [K]": float(np.sqrt(np.mean(e ** 2))),
                     "max |error| [K]": float(np.abs(e).max()), "mean error [K]": float(e.mean())})
    import pandas as pd
    return pd.DataFrame(rows)


def plot_rig_comparison(r, meas, pairs, bc=None, title="", save=None):
    """Model vs measured thermocouples (left column) and the measured inputs + model salt flow (right).
    pairs: {label: (model key in r, measured name in meas)}."""
    import matplotlib.pyplot as plt
    tm = r["t"] / 60.0
    fig, ax = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    salt_pairs = {k: v for k, v in pairs.items() if not k.lower().startswith("sco2")}
    co2_pairs = {k: v for k, v in pairs.items() if k.lower().startswith("sco2")}
    for a, group in ((ax[0, 0], salt_pairs), (ax[1, 0], co2_pairs)):
        for c, (label, (km, kd)) in zip(colors, group.items()):
            td, Td = meas[kd]
            a.plot(td / 60.0, Td, color=c, lw=1.0, alpha=0.6, label=f"{label}, measured")
            a.plot(tm, r[km], color=c, lw=2.0, ls="--", label=f"{label}, model")
        a.set_ylabel("Temperature [°C]")
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    ax[0, 0].set_title("Salt thermocouples")
    ax[1, 0].set_title("sCO2 outlet")
    if bc is not None:
        b = [bc(t) for t in r["t"]]
        ax[0, 1].plot(tm, [x["T_tank"] for x in b], color=colors[0], label="Tank (bath) T, input [°C]")
        ax[0, 1].plot(tm, [x["T_co2_in"] for x in b], color=colors[1], label="sCO2 inlet T, input [°C]")
        ax[0, 1].legend(fontsize=8)
        a2 = ax[0, 1].twinx()
        a2.plot(tm, [60 * x["m_co2"] for x in b], color=colors[2], label="sCO2 flow, input [kg/min]")
        a2.set_ylabel("sCO2 flow [kg/min]")
        a2.legend(fontsize=8, loc="lower right")
    ax[0, 1].set_title("Measured inputs (boundary conditions)")
    ax[0, 1].set_ylabel("Temperature [°C]")
    ax[0, 1].grid(alpha=0.3)
    ax[1, 1].plot(tm, r["m_salt"], color=colors[3])
    ax[1, 1].set_title("Salt flow (model, from the pump curve)")
    ax[1, 1].set_ylabel("Salt flow [kg/s]")
    ax[1, 1].grid(alpha=0.3)
    for a in ax[1]:
        a.set_xlabel("Time from start [min]")
    fig.suptitle(title)
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150)
    plt.show()
    return fig


if __name__ == "__main__":
    check_one_box(method="BDF")
    check_one_box(method="Radau")
    check_stiff_box()
