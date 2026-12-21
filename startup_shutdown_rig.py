"""
startup_shutdown_rig.py
=======================
Start-up (fill) and shutdown (drain) of the loop, 18 Dec 2026, 16:24:00-16:32:15, against the rig.

Inputs (measured): tank (bath) temperature TC-7, sCO2 inlet T (TC-3), sCO2 mass flow, sCO2 pressure (HX outlet).
Pump (user, 20 Dec; the VFD signal is frozen in this file): step changes, no ramps:
    16:24:30 on at 30 Hz, 16:29:00 -> 50 Hz, 16:30:30 -> 30 Hz, 16:31:30 off.   Tape heaters off (user).
Start state: loop empty (pump off), salt only in the pump column; pipe walls at the dry TC readings at 16:24:00
(riser TC-1, top run TC-2, HX outer tube TC-5, return TC-6); HX inner tube at the sCO2 temperature (sCO2 flowing).
Fill model of solver_transient (front moving with the pump flow; drain back by gravity in DRAIN_S seconds).
Loop, pump, HX: MSLoop_Steady_State_V1.ipynb, HX insulated (adiabatic shell) as in V2/V3 on 18 Dec.

Usage: python startup_shutdown_rig.py [pump_start_hh:mm:ss]
"""
import sys, os, time
import numpy as np
import pandas as pd

import hx_transient_rig as H
import loop_transient_rig as L
from hx import TubeInTube
from steady_state_solver import solve_steady
from solver_transient import LoopTransient, HXTransient, uniform_start
from compare import read_logger as read_raw

SALT_LOG = os.environ.get("SS_SALT", "Startup_Shutdown_MS.csv")
SCO2_LOG = os.environ.get("SS_SCO2", "Startup_Shutdown_sCO2.csv")
T0, T1 = "2026-12-18 16:24:00", "2026-12-18 16:32:15"
PUMP_STEPS = [("16:24:30", 30.0), ("16:29:00", 50.0), ("16:30:30", 30.0), ("16:31:30", 0.0)]   # (clock, Hz)
DRAIN_S = 10.0
OUT = H.OUT_DIR
TAGS = {"TC-1": ("TC-1", "Immersion TC 1"), "TC-2": ("TC-2", "Immersion TC 2"),
        "TC-5": ("TC-3", "Immersion TC 5"), "TC-6": ("TC-4", "Immersion TC 6"),
        "TC-4": ("T_co2_out", "Immersion TC 4")}


def series(df, col, t0, t1, smooth_s):
    a, b = t0 - pd.Timedelta(seconds=300), t1 + pd.Timedelta(seconds=300)
    w = df[(df["time"] >= a) & (df["time"] <= b)][["time", col]].copy()
    w[col] = pd.to_numeric(w[col].astype(str).str.replace(",", ""), errors="coerce")
    w = w.dropna().groupby("time", as_index=False).mean().set_index("time")[col]
    if smooth_s > 1:
        w = w.rolling(f"{int(smooth_s)}s", center=True).mean()
    return (w.index - t0).total_seconds().to_numpy(), w.to_numpy(float)


def run(verbose=True):
    s, c = read_raw(SALT_LOG), read_raw(SCO2_LOG)
    t0, t1 = pd.Timestamp(T0), pd.Timestamp(T1)
    d = {"T_tank": series(s, "Bath Temp", t0, t1, 5), "T_co2_in": series(s, "Immersion TC 3", t0, t1, 30),
         "m_co2": series(c, "Mass Flow", t0, t1, 10), "P": series(c, "Upstream Abs Pres", t0, t1, 10)}
    d["m_co2"] = (d["m_co2"][0], d["m_co2"][1] / 60.0)
    d["P"] = (d["P"][0], d["P"][1] * 1e5)
    meas = {k: series(s, col, t0, t1, 1) for k, (_, col) in TAGS.items()}
    f = lambda k, t: float(np.interp(t, *d[k]))
    steps = [((pd.Timestamp(f"2026-12-18 {c}") - t0).total_seconds(), hz) for c, hz in PUMP_STEPS]
    t_on_s, t_off_s = steps[0][0], steps[-1][0]

    def hz_at(t):
        hz = 0.0
        for ts, v in steps:
            if t >= ts:
                hz = v
        return hz
    t_end = (t1 - t0).total_seconds()

    g = L.build_loop(); loop = g["my_loop"]
    P0 = f("P", 0.0)
    hx = TubeInTube(inner_od_in=0.5, inner_wall_in=0.065, outer_od_in=1.25, outer_wall_in=0.065,
                    co2_P_MPa=P0 / 1e6, co2_P_at="outlet", co2_T_in_C=f("T_co2_in", 0.0), co2_m_kg_s=f("m_co2", 0.0),
                    arrangement="counter", coil_correction=True, salt_coil_correction=True, coil_extent="bends",
                    shell_loss=False, sub_segments=H.SUB_SEG, co2_roughness=0.0, salt_roughness=0.0)
    loop.hx_model = hx
    res = solve_steady(loop, hz=30.0, T_amb=g["T_AMB"], T_tank=f("T_tank", 0.0), hx=hx,
                       k_ins=g["K_INS"], h_out=g["H_OUT"])            # only sets up cells and properties
    lt = LoopTransient(res, k_ins=g["K_INS"], h_out=g["H_OUT"], T_room=g["T_AMB"], fill_model=True, drain_s=DRAIN_S)

    # ---- empty loop at 16:24:00: wall temperatures from the dry TCs ----
    dry = {k: float(meas[k][1][np.argmin(abs(meas[k][0]))]) for k in ("TC-1", "TC-2", "TC-5", "TC-6")}
    T_co2_0 = f("T_co2_in", 0.0)
    y = uniform_start(lt, f("T_tank", 0.0), T_wall=dry["TC-1"], T_co2=T_co2_0)
    tc = dict(lt._tc_cells())                      # model names: TC-1, TC-2, TC-3 (= TC-5), TC-4 (= TC-6)
    i_hx0 = int(np.argmax(lt.is_hx)); i_hx1 = i_hx0 + int(np.sum(lt.is_hx)) - 1
    for i in lt.i_pipe:                            # piecewise wall temperature along the loop
        Tw = (dry["TC-1"] if i <= (tc["TC-1"] + tc["TC-2"]) // 2 else
              dry["TC-2"] if i < i_hx0 else dry["TC-6"])
        y[lt.slot[i] + 1] = Tw
    a, e = lt.slot["hx"]
    blk = y[a:e].reshape(lt.hxt.n, HXTransient.NV)
    blk[:, 1] = T_co2_0 + 2.0                      # inner tube: cooled by the flowing sCO2
    blk[:, 2] = dry["TC-5"]                        # outer tube (insulated)
    y[a:e] = blk.ravel()
    y = lt.start_idle(y, f("T_tank", 0.0))

    def bc(t):
        return {"T_tank": f("T_tank", t), "hz": hz_at(t),
                "T_co2_in": f("T_co2_in", t), "m_co2": f("m_co2", t), "dP_co2": f("P", t) - P0}
    tw = time.time()
    rt = lt.run(t_end, y0=y, bc=bc, dt_out=1.0, chunk=1.0, fill_chunk=0.1, verbose=False)
    keys = [k for k in rt if isinstance(rt[k], np.ndarray) and np.ndim(rt[k]) == 1 and len(rt[k]) == len(rt["t"])]
    mdl = pd.DataFrame({k: rt[k] for k in keys})
    if "phase" in rt:
        mdl["phase"] = rt["phase"]
    if verbose:
        print(f"pump steps {PUMP_STEPS}; dry walls {dry}; "
              f"{lt.N} ODEs, {time.time() - tw:.0f} s")
    return mdl, meas, d, dict(t_on=t_on_s, t_off=t_off_s, steps=steps)


def arrival(t, T, jump=40.0):
    """First time the temperature rises by more than `jump` K within 5 s (salt front)."""
    for k in range(len(t)):
        j = np.searchsorted(t, t[k] + 5.0)
        if j < len(t) and T[j] - T[k] > jump:
            return t[k]
    return np.nan


def compare(mdl, meas, ev):
    rows = []
    for tag, (mk, _) in TAGS.items():
        tt, T = meas[tag]
        tm_arr = arrival(mdl.t.to_numpy(), mdl[mk].to_numpy())
        ex_arr = arrival(tt, T)
        row = {"TC": tag, "arrival meas [s]": ex_arr, "arrival model [s]": tm_arr}
        s50, s30 = ev["steps"][1][0], ev["steps"][2][0]
        for lab, lo, hi in (("fill (arrival to +60 s)", ex_arr, ex_arr + 60), ("30 Hz", ex_arr + 60, s50),
                            ("50 Hz", s50, s30), ("30 Hz again", s30, ev["t_off"]), ("after stop", ev["t_off"], 1e9),
                            ("all after fill minute", ex_arr + 60, 1e9)):
            ok = (tt >= lo) & (tt < hi) & (tt <= mdl.t.iloc[-1]) & np.isfinite(T)
            if ok.sum() == 0:
                continue
            e = np.interp(tt[ok], mdl.t, mdl[mk]) - T[ok]
            row[f"{lab} RMSE"] = np.sqrt(np.mean(e ** 2)); row[f"{lab} mean"] = e.mean()
        rows.append(row)
    return pd.DataFrame(rows)


def plot(mdl, meas, d, ev, tab, name="fig_startup_shutdown"):
    import matplotlib as mpl, matplotlib.pyplot as plt
    from matplotlib.ticker import AutoMinorLocator
    mpl.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
        "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold", "font.size": 14,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "axes.linewidth": 1.8, "lines.linewidth": 2.0, "savefig.dpi": 300, "savefig.bbox": "tight"})
    colr = {"TC-1": "black", "TC-2": "#e6ab02", "TC-5": "#DC143C", "TC-6": "#008000", "TC-4": "#4169E1"}
    lab = {"TC-1": "TC-1, riser", "TC-2": "TC-2, HX salt inlet", "TC-5": "TC-5, HX salt outlet",
           "TC-6": "TC-6, return line", "TC-4": "TC-4, HX sCO$_2$ outlet"}
    fig, axs = plt.subplots(3, 2, figsize=(14, 12), sharex=True); axs = axs.ravel()
    for a, tag in zip(axs, TAGS):
        tt, T = meas[tag]; ok = (tt >= 0) & (tt <= mdl.t.iloc[-1])
        a.fill_between(tt[ok] / 60, T[ok] - H.U_TC, T[ok] + H.U_TC, color=colr[tag], alpha=0.18, lw=0)
        a.plot(tt[ok] / 60, T[ok], color=colr[tag], label="Experimental")
        a.plot(mdl.t / 60, mdl[TAGS[tag][0]], "k--", lw=1.8, label="1-D model")
        for x, _ in ev["steps"]:
            a.axvline(x / 60, color="0.5", ls=":", lw=1.2)
        a.set_title(lab[tag], fontsize=14); a.set_ylabel("Temperature (°C)")
        a.grid(True, color="0.85", lw=0.8); a.xaxis.set_minor_locator(AutoMinorLocator(2))
        a.legend(loc="lower center", fontsize=11, frameon=True, edgecolor="black", fancybox=False)
    a = axs[5]
    a.plot(d["T_tank"][0] / 60, d["T_tank"][1], color="#8B4513", label="Bath TC-7 (input)")
    a.set_ylabel("Temperature (°C)"); a2 = a.twinx()
    a2.plot(mdl.t / 60, mdl.m_salt, color="#008000", ls="-.", label="Salt flow (model)")
    a2.plot(d["m_co2"][0] / 60, d["m_co2"][1] * 10, color="black", lw=1, label="sCO$_2$ flow × 10 (input)")
    a2.set_ylabel("Flow (kg/s)"); a.set_title("Inputs and salt flow", fontsize=14); a.grid(True, color="0.85", lw=0.8)
    h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, loc="center left", fontsize=10, frameon=True, edgecolor="black", fancybox=False)
    for a in axs: a.set_xlim(0, mdl.t.iloc[-1] / 60)
    for a in axs[4:]: a.set_xlabel("Time (min)")
    fig.suptitle("Start-up, pump steps 30 → 50 → 30 Hz and shutdown, 18 Dec 2026: experimental vs 1-D model (tapes off)", y=0.995)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, name + ".png")); fig.savefig(os.path.join(OUT, name + ".pdf"))
    plt.close(fig)


if __name__ == "__main__":
    mdl, meas, d, ev = run()
    mdl.to_csv(os.path.join(OUT, "startup_shutdown_model.csv"), index=False)
    tab = compare(mdl, meas, ev)
    tab.to_csv(os.path.join(OUT, "startup_shutdown_metrics.csv"), index=False)
    pd.set_option("display.width", 220)
    print(tab.round(2).to_string(index=False))
    plot(mdl, meas, d, ev, tab)


# =============================================================
#  Individual figures (same style as loop_transient_rig.plot_individual)
# =============================================================
def plot_individual(mdl, meas, d, ev, tab, run="V4"):
    """One figure per TC (measured ±U band, model, pump events), input temperatures, flows.
    Saved as fig_V4_<TC>.png/.pdf in OUT. Returns the PNG paths."""
    import matplotlib.pyplot as plt
    _style, _finish = L._style, L._finish
    _style()
    t_end = mdl.t.iloc[-1] / 60
    xlab = "Time (min)"
    tb = tab.set_index("TC")
    t0, t1 = pd.Timestamp(T0), pd.Timestamp(T1)
    ev_lines = {"salt": [ts for ts, _ in ev["steps"]],
                "sco2": L.sco2_pump_steps(SCO2_LOG, t0, t1, reader=read_raw)}
    paths = []

    def events(ax):
        L.draw_events(ax, ev_lines)

    for tag, (key, _) in TAGS.items():
        col, mk = L.TC_STYLE[tag]
        tt, T = meas[tag]; ok = (tt >= 0) & (tt <= mdl.t.iloc[-1])
        fig, ax = plt.subplots(figsize=(10, 7))
        events(ax)
        ax.fill_between(tt[ok] / 60, T[ok] - H.U_TC, T[ok] + H.U_TC, color=col, alpha=0.18, lw=0, zorder=1,
                        label=f"Experimental ±{H.U_TC:g} K")
        ax.plot(tt[ok] / 60, T[ok], color=col, marker=mk, mfc="white", mec=col, mew=1.6,
                markevery=max(1, ok.sum() // 12), label="Experimental", zorder=2)
        ax.plot(mdl.t / 60, mdl[key], color="black", ls="--", lw=2.5, label="1-D model", zorder=3)
        r = tb.loc[tag]
        ax.plot([], [], " ", label=f"After 1st min: RMSE {r['all after fill minute RMSE']:.1f} K, "
                                   f"mean {r['all after fill minute mean']:+.1f} K")
        ax.set_title(f"Test Run {run}: {L.TC_LABEL[tag]}", pad=10)
        ax.set_ylabel("Temperature (°C)"); ax.set_xlim(0, t_end)
        p = os.path.join(OUT, f"fig_{run}_{tag}")
        _finish(fig, ax, p, xlab, headroom=0.45); plt.close(fig); paths.append(p + ".png")

    # input temperatures: bath (tank) and sCO2 inlet
    s = read_raw(SALT_LOG)
    fig, ax = plt.subplots(figsize=(10, 7))
    events(ax)
    for col_name, lab, col, mk in (("Bath Temp", "TC-7, tank (bath)", "#8B4513", "<"),
                                   ("Immersion TC 3", "TC-3, sCO$_2$ inlet", "#999999", "D")):
        tt, T = series(s, col_name, t0, t1, 1); ok = (tt >= 0) & (tt <= mdl.t.iloc[-1])
        ax.plot(tt[ok] / 60, T[ok], color=col, marker=mk, mfc="white", mec=col, mew=1.6,
                markevery=max(1, ok.sum() // 12), label=lab)
    ax.set_title(f"Test Run {run}: Input Temperatures", pad=10)
    ax.set_ylabel("Temperature (°C)"); ax.set_xlim(0, t_end)
    p = os.path.join(OUT, f"fig_{run}_inputs_T")
    _finish(fig, ax, p, xlab, headroom=0.30); plt.close(fig); paths.append(p + ".png")

    # flows: sCO2 (input) and salt (model, pump curve)
    fig, ax = plt.subplots(figsize=(10, 7))
    events(ax)
    tt, M = d["m_co2"]; ok = (tt >= 0) & (tt <= mdl.t.iloc[-1])
    ax.plot(tt[ok] / 60, M[ok], color="black", marker="o", mfc="white", mec="black", mew=1.6,
            markevery=max(1, ok.sum() // 12), label="sCO$_2$ flow (input)")
    ax.set_ylabel("sCO$_2$ mass flow (kg/s)"); ax.set_xlim(0, t_end)
    ax2 = ax.twinx()
    ax2.plot(mdl.t / 60, mdl.m_salt, color="#008000", ls="-.", lw=2.5)
    ax2.set_ylabel("Salt mass flow (kg/s)", color="#008000"); ax2.tick_params(axis="y", colors="#008000")
    ax.plot([], [], color="#008000", ls="-.", lw=2.5, label="Salt flow (model, pump curve)")
    ax.set_title(f"Test Run {run}: Mass Flow Rates", pad=10)
    p = os.path.join(OUT, f"fig_{run}_flows")
    _finish(fig, ax, p, xlab, ncol=1, headroom=0.45, extra_axes=(ax2,)); plt.close(fig); paths.append(p + ".png")
    return paths
