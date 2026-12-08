"""
steady_state_solver.py
======================
Steady-state thermal-hydraulic solver for the UCF molten salt loop.

What it solves (all at steady state):
    - salt temperature and outer-wall temperature in every cell (~5 cm) along the loop
    - the mass-flow rate: pump pressure rise = friction + bends/fittings + exit loss + buoyancy
      (buoyancy = hot, lighter salt in the riser vs cooler salt elsewhere), at the given VFD Hz
      — or a fixed flow if you give one
    - the tank temperature: the salt returns to the tank, mixes, and is pumped out again,
      so at steady state  heat in = heat out  around the whole system

Heat paths in every cell:
    salt  <-- convection + wall conduction -->  outer wall  <-- insulation + air -->  room
    tape-heater power goes into the outer wall

Heat exchanger: TubeInTube (hx.py) on the cells of the HXCoil piece. The salt there gives heat
to the sCO2, and (shell_loss=True) loses heat through the outer tube + insulation to the room.

Usage in the notebook (Cell 6):
    res = solve_steady(my_loop, hz=VFD_HZ, T_tank=500, hx=HX, k_ins=K_INS, h_out=H_OUT)
The results are shown by the report (report.py, Cell 8).
"""

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from correlations import friction_factor, friction_factor_annulus, insulation_U, salt_wall_hA, k_temp_mat
from common import engineering_plot, style_axes, style_legend, mark_hx, INK, G, LPM, value_at
from hx import make_hx


# =============================================================
#  Build the cell mesh from the loop segments
# =============================================================
def _mesh(loop, hx, T_amb, k_ins, h_out):
    """Split every segment into cells and store the fixed (temperature-independent) data."""
    cells = []
    has_hx = any(getattr(s, "hx", False) for s in loop.segments)
    if hx is not None and not has_hx:
        raise ValueError("The loop has no HXCoil piece, but an HX model was given.")
    x = 0.0
    loop_L = float(sum(s.length for s in loop.segments))      # for d/l in the VDI G1 tube equation
    z = loop.z0
    for j, s in enumerate(loop.segments):
        n = max(1, int(s.n_cells))
        dx = s.length / n
        is_hx = bool(getattr(s, "hx", False)) and hx is not None
        q_heat = value_at(s.power) / s.length if s.length > 0 else 0.0      # W/m into the wall
        # W/m-K, wall -> room, as a function of the wall temperature (k_ins may depend on temperature)
        U_fun = (lambda Tw, s=s: insulation_U(s.D, s.wall_t, s.ins_t, k_ins, h_out, T_wall=Tw, T_amb=T_amb))
        # salt flow passage: the loop tube, or (HX cells) the passage the HX model gives (e.g. an annulus)
        Dh, A, rough, a_ann = s.D, np.pi * s.D ** 2 / 4, s.roughness, None
        if is_hx:
            if hasattr(hx, "salt_flow"):
                Dh, A, rough = hx.salt_flow()
            if hasattr(hx, "salt_annulus_ratio"):
                a_ann = hx.salt_annulus_ratio()
            U_fun = ((lambda Tw, s=s: hx.shell_U_per_m(s.ins_t, k_ins, h_out, T_wall=Tw, T_amb=T_amb))
                     if hasattr(hx, "shell_U_per_m") else (lambda Tw: 0.0))
        for i in range(n):
            c = {"seg": j, "name": s.name, "dx": dx, "dz": s.dz / n, "D": s.D, "wall_t": s.wall_t,
                 "Dh": Dh, "A": A, "rough": rough, "a_ann": a_ann, "L_loop": loop_L, "x_start": x, "z_start": z, "is_hx": is_hx,
                 "q_W": 0.0 if is_hx else q_heat * dx, "U_fun": U_fun, "Ue": U_fun(300.0) * dx,
                 "T_ext": T_amb, "wall": s.wall, "coil": getattr(s, "coil", None)}
            x += dx
            z += s.dz / n
            c["x_end"], c["z_end"] = x, z
            cells.append(c)
    idx = [i for i, c in enumerate(cells) if c["is_hx"]]
    if idx and idx != list(range(idx[0], idx[-1] + 1)):
        raise ValueError("HX pieces must be next to each other (one continuous HX).")
    return cells


# =============================================================
#  Energy: march the salt around the loop for a given inlet T and flow
# =============================================================
def _cell(c, salt, T, m):
    """One ordinary cell (heater / insulation). Returns T_out, T_mid, Tw, q_salt, q_loss."""
    cp = float(salt.cp(T))
    # salt -> outer wall: convection in series with wall conduction
    d_l = c["D"] / c["L_loop"]                                 # developed flow: l = whole loop (VDI G1)
    q, Te = c["q_W"], c["T_ext"]
    # salt film + wall (hA), insulation (Ue): both depend on the wall temperature
    #   - insulation k(T_mean)              (Temp-Mat data sheet)
    #   - salt (Pr/Pr_w)^0.11 at the inner wall temperature   (VDI G1 Eq. 40)
    hA, h = salt_wall_hA(salt, T, m, c["D"], c["wall_t"], c["dx"], c["wall"], d_l=d_l)
    Ue = c["U_fun"](T) * c["dx"]                               # first guess: wall at the salt T
    for _ in range(2):
        Tw_est = (q + hA * T + Ue * Te) / (hA + Ue)            # outer wall
        T_iw = T + hA * (Tw_est - T) / (h * np.pi * c["D"] * c["dx"])   # inner wall
        hA, h = salt_wall_hA(salt, T, m, c["D"], c["wall_t"], c["dx"], c["wall"], d_l=d_l, Tw=T_iw)
        Ue = c["U_fun"](Tw_est) * c["dx"]
    # wall balance:  q + hA (T - Tw) + Ue (Te - Tw) = 0   ->   Tw = (q + hA T + Ue Te) / (hA + Ue)
    # heat into salt = hA (Tw - T) = a - b T
    a = hA * (q + Ue * Te) / (hA + Ue)
    b = hA * Ue / (hA + Ue)
    mcp = m * cp
    To = (mcp * T + a - 0.5 * b * T) / (mcp + 0.5 * b)
    Tm = 0.5 * (T + To)
    Tw = (q + hA * Tm + Ue * Te) / (hA + Ue)
    return To, Tm, Tw, mcp * (To - T), Ue * (Tw - Te)


def _march(cells, salt, T_in, m, hx=None):
    """Salt and wall temperature in every cell, steady state, for inlet T_in [°C] and flow m [kg/s].
    The HX cells are handed to the HX model (hx.py) as one block."""
    n = len(cells)
    T_out, T_mid, Tw, q_salt, q_loss, q_hx = (np.zeros(n) for _ in range(6))
    T = T_in
    i = 0
    while i < n:
        if cells[i]["is_hx"]:
            j = i
            while j < n and cells[j]["is_hx"]:
                j += 1
            for c in cells[i:j]:                                  # HX shell loss at the salt inlet T
                c["Ue"] = c["U_fun"](T) * c["dx"]
            r = hx.march(cells[i:j], salt, T, m)
            T_out[i:j], T_mid[i:j], Tw[i:j] = r["T_out"], r["T_mid"], r["Tw"]
            q_salt[i:j], q_hx[i:j] = r["q_salt"], r["q_hx"]
            if "q_loss" in r:                                   # HX shell heat loss to the room
                q_loss[i:j] = r["q_loss"]
            T = T_out[j - 1]
            i = j
            continue
        T_out[i], T_mid[i], Tw[i], q_salt[i], q_loss[i] = _cell(cells[i], salt, T, m)
        T = T_out[i]
        i += 1
    return T_out, T_mid, Tw, q_salt, q_loss, q_hx


# =============================================================
#  Momentum: flow from pump vs losses + buoyancy
# =============================================================
def _loop_dp(loop, cells, T_mid, m, T_tank):
    """Pressure the pump must supply at flow m [kg/s] with the given temperature field [Pa],
    split into (friction, minor, exit, buoyancy, static)."""
    salt = loop.salt
    rho_t = float(salt.rho(T_tank))
    rho = salt.rho(T_mid)
    mu = salt.mu(T_mid)
    D = np.array([c["Dh"] for c in cells])                    # hydraulic diameter (annulus in the HX)
    A = np.array([c["A"] for c in cells])                     # flow area
    dx = np.array([c["dx"] for c in cells])
    dz = np.array([c["dz"] for c in cells])
    v = m / (rho * A)
    Re = rho * np.abs(v) * D / mu
    f = friction_factor(Re, np.array([c["rough"] for c in cells]) / D)
    for i, c in enumerate(cells):                              # HX annulus: VDI G2 Eq. 16-17
        if c.get("a_ann") is not None:
            f[i] = float(friction_factor_annulus(Re[i], c["a_ann"], c["rough"] / c["Dh"]))
    q_dyn = 0.5 * rho * v * np.abs(v)
    dp_fric = f * dx / D * q_dyn
    # minor losses per segment, at the segment's mean conditions
    seg = np.array([c["seg"] for c in cells])
    dp_minor = np.zeros(len(cells))
    for j, s in enumerate(loop.segments):
        idx = np.where(seg == j)[0]
        Re_j = float(np.mean(Re[idx]))
        rr = float(np.mean([cells[i]["rough"] / cells[i]["Dh"] for i in idx]))   # annulus in the HX
        dp_minor[idx[-1]] = float(s.K_total(Re_j, rel_rough=rr)) * float(np.mean(q_dyn[idx]))
    rho_end, v_end = rho[-1], v[-1]
    dp_exit = 0.5 * rho_end * v_end * abs(v_end)
    dp_buoy = float(np.sum((rho - rho_t) * G * dz))           # >0: loop salt heavier on the way up
    dp_static = rho_t * G * loop.static_head()
    return dp_fric, dp_minor, dp_exit, dp_buoy, dp_static


def _flow_from_pump(loop, cells, T_mid, T_tank, N):
    """Mass flow [kg/s] where pump pressure = loop pressure need, at pump speed N [rpm]."""
    pump = loop.pump
    rho_t = float(loop.salt.rho(T_tank))

    def gap(m):
        fr, mn, ex, bu, st = _loop_dp(loop, cells, T_mid, m, T_tank)
        need = fr.sum() + mn.sum() + ex + bu + st
        return rho_t * G * float(pump.head(m / rho_t, N)) - need

    m_hi = 1.5 * pump.Q_end(N=N) * rho_t
    if gap(1e-6) <= 0:
        return 0.0, "pump cannot overcome the loop at this speed (no forced flow)"
    note = ""
    if gap(m_hi) > 0:
        return m_hi, "flow is beyond 1.5x the end of the pump curve — result unreliable"
    m = brentq(gap, 1e-6, m_hi, xtol=1e-7)
    if m > pump.Q_end(N=N) * rho_t:
        note = "operating point is past the end of the datasheet pump curve (extrapolated)"
    return m, note


# =============================================================
#  Main steady-state solve
# =============================================================
def solve_steady(loop, hz=None, flow_lpm=None, T_amb=25.0, hx=None, T_tank=None,
                 tank_heater_W=0.0, tank_loss_W=0.0, k_ins=k_temp_mat, h_out=10.0,
                 T_guess=300.0, tol=1e-4, max_iter=60):
    """Steady-state temperatures and flow.

    loop          : LoopLayout (Cell 5)
    hz            : VFD frequency [Hz]  (flow found from the pump curve)   -- give hz OR flow_lpm
    flow_lpm      : fixed flow [L/min] (skips the pump)
    T_amb         : room temperature [°C]
    hx            : TubeInTube(...) from hx.py; None = no HX
    T_tank        : fix the tank (pump outlet) temperature [°C]. The solver then reports how much heat
                    the tank must gain or lose to hold it. Leave None to let the tank temperature float
                    to where heat in = heat out.
    tank_heater_W : heater power on the tank [W]  (only used when T_tank is None)
    tank_loss_W   : heat lost from the tank to the room [W] (fixed estimate)
    k_ins         : insulation conductivity: k_temp_mat (default, Alpha Temp-Mat data sheet, k(T_mean)),
                    or a constant [W/m-K]
    h_out         : outside air coefficient [W/m²-K]
    """
    if (hz is None) == (flow_lpm is None):
        raise ValueError("Give either hz= (VFD frequency) or flow_lpm= (fixed flow), not both.")
    salt = loop.salt
    hx = make_hx(hx)
    cells = _mesh(loop, hx, T_amb, k_ins, h_out)
    if hz is not None:
        loop.pump.check_hz(hz)                                  # stop if outside the VFD range
    N = float(loop.pump.hz_to_rpm(hz)) if hz is not None else None
    Q_tank = tank_heater_W - tank_loss_W
    fixed_tank = T_tank is not None
    T_tank = float(T_tank) if fixed_tank else float(T_guess)
    T_mid = np.full(len(cells), T_tank)
    m = (flow_lpm * LPM * float(salt.rho(T_tank))) if flow_lpm is not None else 1.0
    flow_note = ""
    converged = False

    for it in range(max_iter):
        # 1) flow for the current temperature field
        if hz is not None:
            m_new, flow_note = _flow_from_pump(loop, cells, T_mid, T_tank, N)
        else:
            m_new = flow_lpm * LPM * float(salt.rho(T_tank))
        if m_new <= 0:
            return {"ok": False, "message": flow_note, "loop": loop}
        m_prev, m = m, m_new

        # 2) tank temperature that closes the energy balance:  m cp (T_tank - T_return) = Q_tank
        def F(Tt):
            T_out = _march(cells, salt, Tt, m, hx)[0]
            return m * float(salt.cp(Tt)) * (Tt - T_out[-1]) - Q_tank

        if fixed_tank:
            T_out, T_mid_new, Tw, q_salt, q_loss, q_hx = _march(cells, salt, T_tank, m, hx)
            dm = abs(m - m_prev) / max(m, 1e-9) if it else 1.0
            T_mid = T_mid_new
            if it > 0 and dm < 1e-6:
                converged = True
                break
            continue

        lo, hi = T_amb + 1e-3, 1500.0
        if F(lo) * F(hi) > 0:
            return {"ok": False, "loop": loop,
                    "message": ("No steady state above room temperature: the heat removed (HX + losses) "
                                "is larger than the heat supplied at every temperature. "
                                "Lower the HX duty or raise the heater power.")}
        T_tank_new = brentq(F, lo, hi, xtol=1e-6)
        T_out, T_mid_new, Tw, q_salt, q_loss, q_hx = _march(cells, salt, T_tank_new, m, hx)

        dT = abs(T_tank_new - T_tank)
        dm = abs(m - m_prev) / max(m, 1e-9)
        T_tank, T_mid = T_tank_new, T_mid_new
        if it > 0 and dT < tol and dm < 1e-6:
            converged = True
            break

    fr, mn, ex, bu, st = _loop_dp(loop, cells, T_mid, m, T_tank)
    tank_net = m * float(salt.cp(T_tank)) * (T_tank - T_out[-1]) if fixed_tank else Q_tank
    return {"ok": True, "fixed_tank": fixed_tank, "tank_net_W": tank_net, "converged": converged, "iterations": it + 1, "loop": loop, "cells": cells,
            "m": m, "hz": hz, "N": N, "flow_note": flow_note, "T_tank": T_tank, "T_amb": T_amb, "hx": hx,
            "T_out": T_out, "T_mid": T_mid, "Tw": Tw, "q_salt": q_salt, "q_loss": q_loss, "q_hx": q_hx,
            "dp_fric": fr, "dp_minor": mn, "dp_exit": ex, "dp_buoy": bu, "dp_static": st,
            "tank_heater_W": tank_heater_W, "tank_loss_W": tank_loss_W}


# =============================================================
#  Results
# =============================================================
def segment_table(res):
    """One row per segment: temperatures, heat flows and pressure drop."""
    loop, cells = res["loop"], res["cells"]
    seg = np.array([c["seg"] for c in cells])
    rows = []
    T_prev = res["T_tank"]
    for j, s in enumerate(loop.segments):
        idx = np.where(seg == j)[0]
        T_in = T_prev
        T_o = res["T_out"][idx[-1]]
        q_in = sum(cells[i]["q_W"] for i in idx)
        q_hx = float(np.sum(res["q_hx"][idx]))
        q_room = float(np.sum(res["q_loss"][idx]))
        dp = float(np.sum(res["dp_fric"][idx]) + np.sum(res["dp_minor"][idx]))
        rows.append({"#": j + 1, "segment": s.name, "length [m]": s.length,
                     "height end [m]": cells[idx[-1]]["z_end"],
                     "T in [°C]": T_in, "T out [°C]": T_o, "ΔT [°C]": T_o - T_in,
                     "max wall [°C]": float(np.max(res["Tw"][idx])),
                     "heater [W]": q_in if q_in else np.nan,
                     "HX removed [W]": q_hx if q_hx else np.nan,
                     "loss to room [W]": q_room,
                     "ΔP flow [kPa]": dp / 1e3})
        T_prev = T_o
    return pd.DataFrame(rows)


def tc_table(res):
    """Predicted salt temperature at each thermocouple."""
    loop, cells = res["loop"], res["cells"]
    seg = np.array([c["seg"] for c in cells])
    rows = []
    for p in loop.points:
        j = p["segment"]
        T = res["T_tank"] if j < 0 else float(res["T_out"][np.where(seg == j)[0][-1]])
        rows.append({"measurement point": p["name"], "distance along loop [m]": p["x m"],
                     "height [m]": p["z m"], "predicted salt T [°C]": T})
    return pd.DataFrame(rows)


@engineering_plot
def plot_temperatures(res, save=None):
    """Salt and wall temperature along the loop, with heater / HX zones and the TCs (loop-drawing style)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    if not res.get("ok"):
        print("NO SOLUTION:", res.get("message"))
        return
    cells = res["cells"]
    x = np.array([0.0] + [c["x_end"] for c in cells])
    T = np.concatenate([[res["T_tank"]], res["T_out"]])
    xm = np.array([0.5 * (c["x_start"] + c["x_end"]) for c in cells])
    fig, ax = plt.subplots(figsize=(11, 5.2))
    mark_hx(ax, cells)
    ax.plot(x, T, color="#d2691e", lw=3.2, label="salt")
    ax.plot(xm, res["Tw"], color="0.3", lw=1.8, ls="--", label="outer wall")
    tc = tc_table(res)
    for _, r in tc.iterrows():
        xt, Tt = r["distance along loop [m]"], r["predicted salt T [°C]"]
        ax.plot(xt, Tt, "o", ms=9, mfc="white", mec=INK, mew=1.6, zorder=5)
        ax.annotate(r["measurement point"], (xt, Tt), xytext=(0, 11), textcoords="offset points",
                    ha="center", fontsize=11, fontweight="bold", color=INK)
    h, l = ax.get_legend_handles_labels()
    h += [Line2D([], [], marker="o", ls="", ms=9, mfc="white", mec=INK, mew=1.6),
          Line2D([], [], color="#1f4e9a", lw=1.4, ls="--")]
    l += ["thermocouple", "heat exchanger (HX) ends"]
    style_axes(ax, "distance along the loop [m]", "temperature [°C]")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.12 * (hi - lo))                    # room for the TC labels under the title
    style_legend(ax, h, l, loc="lower left")
    ttl = f"{res['m']:.3f} kg/s"
    if res["hz"] is not None:
        ttl = f"{res['hz']:.1f} Hz, " + ttl
    ax.set_title(f"STEADY-STATE TEMPERATURES ({ttl}, TANK {res['T_tank']:.1f} °C)")
    fig.tight_layout()
    fig.canvas.draw()
    if save:
        fig.savefig(save, dpi=150)
    plt.show()
