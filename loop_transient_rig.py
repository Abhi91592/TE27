"""
loop_transient_rig.py
=====================
Transient validation of the WHOLE LOOP against the rig tests V1, V2, V3 (Sec. 3.3).

Inputs (measured, time-varying):
    tank (bath) temperature TC-7   -> salt entering the pump          ("Bath Temp", 30 s centred mean)
    pump speed                     -> salt flow from the pump curve + loop losses + buoyancy (quasi-steady,
                                      re-solved every FLOW_UPDATE_S); V1: logged pump command; V2/V3: step times
    sCO2 inlet T (TC-3), sCO2 mass flow, sCO2 pressure at the HX outlet ("Upstream Abs Pres")
Predicted and compared: TC-1 (riser), TC-2 (HX salt in), TC-5 (HX salt out), TC-6 (return), TC-4 (sCO2 out).
Loop, pump and HX: exactly as in MSLoop_Steady_State_V1.ipynb (Cells 2-5): bare tubing h_out 8.6 W/m2K
(C1), room 27 °C, tape heaters off. HX shell: V1 bare (h_out 8.6), V2/V3 adiabatic (insulated).
Start: steady loop at the t0 inputs; first minutes left out of the metrics (hx_transient_rig.RUNS skip_s).
Nothing is fitted to these runs.

Usage:  python loop_transient_rig.py            (V1 V2 V3)
        python loop_transient_rig.py V2
"""
import sys, os, json, time
import numpy as np
import pandas as pd

from pump import Pump
from loop import Straight, Bend, Fitting, Thermocouple, KLoss, HXCoil, TapeHeater, LoopLayout
from hx import TubeInTube
from properties import HitecSalt
from correlations import k_temp_mat
from steady_state_solver import solve_steady
from solver_transient import LoopTransient
import hx_transient_rig as H

FLOW_UPDATE_S = 1.0           # s, salt flow re-solved from the pump curve (Eq. 4) every second
DT_OUT_S = 1.0               # s, results stored every second (logger rate)
OUT_DIR = H.OUT_DIR
# paper tag -> model key (the loop model uses the old names: TC-3 = HX salt outlet, TC-4 = return line)
MODEL_KEY = {"TC-1": "TC-1", "TC-2": "TC-2", "TC-5": "TC-3", "TC-6": "TC-4", "TC-4": "T_co2_out"}
LOG_COL = {"TC-1": "Immersion TC 1", "TC-2": "Immersion TC 2", "TC-3": "Immersion TC 3",
           "TC-4": "Immersion TC 4", "TC-5": "Immersion TC 5", "TC-6": "Immersion TC 6", "TC-7": "Bath Temp"}


def build_loop():
    """Loop + pump + HX from the V1 steady notebook (Cells 2-5), no drawings."""
    nb = json.load(open("MSLoop_Steady_State_V1.ipynb"))
    cell = lambda i: "".join(nb["cells"][i]["source"])
    g = {"__name__": "nb"}
    exec("from common import show, LPM, GPM, FT\nfrom properties import HitecSalt, property_tables\n"
         "from correlations import correlation_check, k_temp_mat\nfrom pump import Pump\n"
         "from loop import Straight, Bend, Fitting, Thermocouple, KLoss, HXCoil, TapeHeater, LoopLayout\n"
         "from hx import TubeInTube\n", g)
    exec(cell(1), g); exec(cell(2), g); exec(cell(3), g)
    c4 = cell(4)
    exec(c4[c4.find("# ---- Pump"):c4.find("# ---- Drawings")], g)
    return g


def run_loop(name, verbose=True):
    cfg = H.RUNS[name]
    g = build_loop()
    d = H.rig_inputs(cfg)
    s = H.read_logger(cfg["salt"])
    t0, t1 = pd.Timestamp(cfg["t0"]), pd.Timestamp(cfg["t1"])
    d["T_tank"] = H._series(s, "Bath Temp", t0, t1, H.SMOOTH_T_S)
    f = lambda k, t: float(np.interp(t, *d[k]))
    P0 = f("P_co2", 0.0)
    hx = TubeInTube(inner_od_in=0.5, inner_wall_in=0.065, outer_od_in=1.25, outer_wall_in=0.065,
                    co2_P_MPa=P0 / 1e6, co2_P_at="outlet", co2_T_in_C=f("T_co2_in", 0.0),
                    co2_m_kg_s=f("m_co2", 0.0), arrangement="counter", coil_correction=True,
                    salt_coil_correction=True, coil_extent="bends", shell_loss=cfg["shell_loss"],
                    sub_segments=H.SUB_SEG, co2_roughness=0.0, salt_roughness=0.0)
    loop = g["my_loop"]; loop.hx_model = hx
    res = solve_steady(loop, hz=f("hz", 0.0), T_amb=g["T_AMB"], T_tank=f("T_tank", 0.0), hx=hx,
                       k_ins=g["K_INS"], h_out=g["H_OUT"])
    if not res["converged"]:
        raise RuntimeError(f"{name}: start state did not converge")
    lt = LoopTransient(res, k_ins=g["K_INS"], h_out=g["H_OUT"], T_room=g["T_AMB"])
    P_set = getattr(hx, "P_set", P0)

    def bc(t):
        return {"T_tank": f("T_tank", t), "hz": f("hz", t), "T_co2_in": f("T_co2_in", t),
                "m_co2": f("m_co2", t), "dP_co2": f("P_co2", t) - P_set}

    t_end = (t1 - t0).total_seconds()
    tw = time.time()
    rt = lt.run(t_end, bc=bc, dt_out=DT_OUT_S, chunk=FLOW_UPDATE_S, verbose=False)
    if verbose:
        print(f"{name}: {cfg['t0']} to {cfg['t1'][-8:]}, start tank {f('T_tank', 0):.1f} °C, "
              f"{f('hz', 0):.1f} Hz -> salt {res['m']:.3f} kg/s; {lt.N} ODEs, {time.time() - tw:.0f} s")
    keys = [k for k in rt if isinstance(rt[k], np.ndarray) and np.ndim(rt[k]) == 1 and len(rt[k]) == len(rt["t"])]
    mdl = pd.DataFrame({k: rt[k] for k in keys})
    os.makedirs(OUT_DIR, exist_ok=True)
    mdl.to_csv(os.path.join(OUT_DIR, f"loop_transient_{name}_model.csv"), index=False)
    meas = {k: H._series(s, c, t0, t1, H.SMOOTH_OUT_S, pad_s=0.0) for k, c in LOG_COL.items()}
    return mdl, meas, d, cfg


def metrics(mdl, meas, skip_s):
    rows = []
    for tag, key in MODEL_KEY.items():
        tt, T = meas[tag]
        ok = (tt >= skip_s) & (tt <= mdl.t.iloc[-1]) & np.isfinite(T)
        e = np.interp(tt[ok], mdl.t, mdl[key]) - T[ok]
        rows.append({"TC": tag, "RMSE [K]": np.sqrt(np.mean(e ** 2)), "mean [K]": e.mean(),
                     "max |e| [K]": np.abs(e).max(), f"within ±{H.U_TC:g} K [%]": 100 * np.mean(np.abs(e) <= H.U_TC),
                     "bias-removed RMSE [K]": np.std(e)})
    return pd.DataFrame(rows)


def plot(name, mdl, meas, d, cfg, tab):
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.ticker import AutoMinorLocator
    mpl.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
        "font.size": 14, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "xtick.major.size": 7, "ytick.major.size": 7, "xtick.minor.size": 3.5, "ytick.minor.size": 3.5,
        "axes.linewidth": 1.8, "lines.linewidth": 2.0, "savefig.dpi": 300, "savefig.bbox": "tight"})
    order = [("TC-7", "TC-7, bath / tank (model input)"), ("TC-1", "TC-1, riser"), ("TC-2", "TC-2, HX salt inlet"),
             ("TC-5", "TC-5, HX salt outlet"), ("TC-6", "TC-6, return line"),
             ("TC-3", "TC-3, HX sCO$_2$ inlet (model input)"), ("TC-4", "TC-4, HX sCO$_2$ outlet")]
    colr = {"TC-1": "black", "TC-2": "#e6ab02", "TC-3": "#999999", "TC-4": "#4169E1", "TC-5": "#DC143C",
            "TC-6": "#008000", "TC-7": "#8B4513"}
    t_end = mdl.t.iloc[-1]
    fig, axs = plt.subplots(4, 2, figsize=(14, 15), sharex=True); axs = axs.ravel()
    tb = tab.set_index("TC")
    for i, (tag, lab) in enumerate(order):
        a = axs[i]; tt, T = meas[tag]; ok = (tt >= 0) & (tt <= t_end)
        a.axvspan(0, cfg["skip_s"] / 60, color="0.9", lw=0, zorder=0)
        a.plot(tt[ok] / 60, T[ok], color=colr[tag], label="Experimental")
        if tag in MODEL_KEY:
            a.fill_between(tt[ok] / 60, T[ok] - H.U_TC, T[ok] + H.U_TC, color=colr[tag], alpha=0.18, lw=0,
                           label=f"Experimental ±{H.U_TC:g} K")
            a.plot(mdl.t / 60, mdl[MODEL_KEY[tag]], "k--", lw=1.8, label="1-D whole loop")
            a.text(0.97, 0.5, f"RMSE {tb.loc[tag, 'RMSE [K]']:.1f} K\nmean {tb.loc[tag, 'mean [K]']:+.1f} K",
                   transform=a.transAxes, ha="right", va="center", fontsize=12, bbox=dict(fc="white", ec="black", lw=1))
            a.legend(loc="upper right", fontsize=11, frameon=True, edgecolor="black", fancybox=False)
        a.set_title(lab, fontsize=14); a.set_ylabel("Temperature (°C)")
        a.xaxis.set_minor_locator(AutoMinorLocator(2)); a.yaxis.set_minor_locator(AutoMinorLocator(2))
        a.grid(True, which="major", color="0.85", lw=0.8)
    a = axs[7]; ok = (d["m_co2"][0] >= 0) & (d["m_co2"][0] <= t_end)
    a.plot(d["m_co2"][0][ok] / 60, d["m_co2"][1][ok], color="black", label="sCO$_2$ flow (input)")
    a2 = a.twinx(); a2.plot(mdl.t / 60, mdl.m_salt, color="#008000", ls="-.", label="Salt flow (model, pump curve)")
    a.set_title("Flows", fontsize=14); a.set_ylabel("sCO$_2$ flow (kg/s)"); a2.set_ylabel("Salt flow (kg/s)", color="#008000")
    a.grid(True, which="major", color="0.85", lw=0.8)
    h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, loc="best", fontsize=11, frameon=True, edgecolor="black", fancybox=False)
    for a in axs[6:]: a.set_xlabel("Time (min)")
    for a in axs: a.set_xlim(0, t_end / 60)
    fig.suptitle(f"Test Run {name}: Experimental vs 1-D Whole-Loop Model "
                 f"(inputs: tank T, pump Hz, sCO$_2$ inlet T, flow, p)", fontsize=15, y=0.995)
    fig.tight_layout()
    p = os.path.join(OUT_DIR, f"fig_loop_transient_{name}")
    fig.savefig(p + ".png"); fig.savefig(p + ".pdf"); plt.close(fig)


if __name__ == "__main__":
    allm = []
    for n in (sys.argv[1:] or ["V1", "V2", "V3"]):
        mdl, meas, d, cfg = run_loop(n)
        tab = metrics(mdl, meas, cfg["skip_s"]); plot(n, mdl, meas, d, cfg, tab)
        tab.insert(0, "run", n); print(tab.round(2).to_string(index=False)); allm.append(tab)
    out = pd.concat(allm)
    out.to_csv(os.path.join(OUT_DIR, "loop_transient_metrics.csv"), index=False)


# =============================================================
#  Individual figures (project plot style, 15 Dec): one figure per thermocouple + inputs + flows
# =============================================================
TC_LABEL = {"TC-1": "TC-1, Riser", "TC-2": "TC-2, HX Salt Inlet", "TC-5": "TC-5, HX Salt Outlet",
            "TC-6": "TC-6, Return Line", "TC-4": "TC-4, HX sCO$_2$ Outlet"}
TC_STYLE = {"TC-1": ("black", "o"), "TC-2": ("#e6ab02", "^"), "TC-5": ("#DC143C", "s"),
            "TC-6": ("#008000", "v"), "TC-4": ("#4169E1", "P")}


# =============================================================
#  Pump step lines (same in every figure)
# =============================================================
EVENT_STYLE = {"salt": dict(color="0.25", ls=(0, (1.5, 2.0)), lw=2.0, label="Salt pump step"),
               "sco2": dict(color="0.55", ls=(0, (7, 2, 1.5, 2, 1.5, 2)), lw=2.0, label="sCO$_2$ pump step")}


def _merge(times, gap=15.0):
    out = []
    for t in sorted(times):
        if not out or t - out[-1] > gap:
            out.append(t)
    return out


def sco2_pump_steps(sco2_file, t0, t1, reader=None):
    """Times [s after t0] where the logged sCO2 pump speed ("Pump Speed", rpm) changes by > 20 rpm."""
    df = (reader or H.read_logger)(sco2_file)
    if "clock" not in df.columns:
        df = df.rename(columns={"time": "clock"})
    w = df[(df["clock"] >= t0) & (df["clock"] <= t1)].set_index("clock")["Pump Speed"]
    w = pd.to_numeric(w.astype(str).str.replace(",", ""), errors="coerce").dropna()
    ch = w.index[w.diff().abs() > 20]
    return _merge([(t - t0).total_seconds() for t in ch])


def salt_pump_steps(cfg, d, t_end):
    """Times [s after t0] of the salt pump steps: from the step list (V2, V3) or the logged pump command (V1)."""
    t0 = pd.Timestamp(cfg["t0"])
    if cfg["hz"] == "logged":
        tt, hz = d["hz"]
        ok = (tt > 0) & (tt < t_end)
        jump = np.abs(np.diff(hz[ok], prepend=hz[ok][0])) > 0.3
        return _merge(list(tt[ok][jump]), gap=30.0)
    return [ts for ts in ((pd.Timestamp(c) - t0).total_seconds() for c, _ in cfg["hz"][1:]) if 0 < ts < t_end]


def draw_events(ax, events):
    """Vertical lines at the pump steps; one legend entry per pump."""
    for kind in ("salt", "sco2"):
        for k, ts in enumerate(events.get(kind, [])):
            st = dict(EVENT_STYLE[kind])
            if k:
                st.pop("label")
            ax.axvline(ts / 60, zorder=1, **st)


def _style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
        "font.size": 20, "axes.labelsize": "large", "axes.titlesize": "large", "legend.fontsize": "medium",
        "xtick.labelsize": "medium", "ytick.labelsize": "medium", "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True, "xtick.major.size": 10, "ytick.major.size": 10,
        "xtick.minor.size": 5, "ytick.minor.size": 5, "axes.linewidth": 2.5, "lines.linewidth": 2.5,
        "lines.markersize": 10, "savefig.dpi": 400, "savefig.bbox": "tight"})


def _finish(fig, ax, path, xlabel, ncol=2, headroom=0.40, extra_axes=()):
    """Common end of every individual figure: minor ticks, major grid, headroom above the data so the framed
    legend sits in empty space (upper centre), save PNG + PDF."""
    from matplotlib.ticker import AutoMinorLocator
    ax.set_xlabel(xlabel)
    for a in (ax, *extra_axes):
        lo, hi = a.get_ylim(); a.set_ylim(lo, hi + headroom * (hi - lo))
        a.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.grid(True, which="major", color="0.85", lw=0.8, zorder=0)
    leg = ax.legend(loc="upper center", ncol=ncol, frameon=True, edgecolor="black", fancybox=False,
                    framealpha=1.0, handlelength=2.6, columnspacing=1.0, fontsize=16)
    leg.get_frame().set_linewidth(1.2)
    fig.tight_layout()
    fig.savefig(path + ".png"); fig.savefig(path + ".pdf")


def plot_individual(name, mdl, meas, d, cfg, tab):
    """One figure per compared thermocouple (measured, ±U band, model), one for the input temperatures,
    one for the flows. Saved as fig_<run>_<TC>.png/.pdf in OUT_DIR. Returns the list of PNG paths."""
    import matplotlib.pyplot as plt
    _style()
    t_end = mdl.t.iloc[-1] / 60
    xlab = "Time (min)"
    tb = tab.set_index("TC")
    t0, t1 = pd.Timestamp(cfg["t0"]), pd.Timestamp(cfg["t1"])
    events = {"salt": salt_pump_steps(cfg, d, mdl.t.iloc[-1]), "sco2": sco2_pump_steps(cfg["sco2"], t0, t1)}
    paths = []
    for tag, key in MODEL_KEY.items():
        col, mk = TC_STYLE[tag]
        tt, T = meas[tag]; ok = (tt >= 0) & (tt <= mdl.t.iloc[-1])
        fig, ax = plt.subplots(figsize=(10, 7))
        draw_events(ax, events)
        if cfg["skip_s"] > 0:
            ax.axvspan(0, cfg["skip_s"] / 60, color="0.9", zorder=0, lw=0, label="Start (not in errors)")
        ax.fill_between(tt[ok] / 60, T[ok] - H.U_TC, T[ok] + H.U_TC, color=col, alpha=0.18, lw=0, zorder=1,
                        label=f"Experimental ±{H.U_TC:g} K")
        ax.plot(tt[ok] / 60, T[ok], color=col, marker=mk, mfc="white", mec=col, mew=1.6,
                markevery=max(1, ok.sum() // 12), label="Experimental", zorder=2)
        ax.plot(mdl.t / 60, mdl[key], color="black", ls="--", lw=2.5, label="1-D model", zorder=3)
        r = tb.loc[tag]
        ax.plot([], [], " ", label=f"RMSE {r['RMSE [K]']:.1f} K, mean {r['mean [K]']:+.1f} K")
        ax.set_title(f"Test Run {name}: {TC_LABEL[tag]}", pad=10)
        ax.set_ylabel("Temperature (°C)"); ax.set_xlim(0, t_end)
        p = os.path.join(OUT_DIR, f"fig_{name}_{tag}")
        _finish(fig, ax, p, xlab); plt.close(fig); paths.append(p + ".png")

    # inputs: tank (bath) and sCO2 inlet temperatures
    fig, ax = plt.subplots(figsize=(10, 7))
    draw_events(ax, events)
    for tag, lab, col, mk in (("TC-7", "TC-7, tank (bath)", "#8B4513", "<"), ("TC-3", "TC-3, sCO$_2$ inlet", "#999999", "D")):
        tt, T = meas[tag]; ok = (tt >= 0) & (tt <= mdl.t.iloc[-1])
        ax.plot(tt[ok] / 60, T[ok], color=col, marker=mk, mfc="white", mec=col, mew=1.6,
                markevery=max(1, ok.sum() // 12), label=lab)
    ax.set_title(f"Test Run {name}: Input Temperatures", pad=10)
    ax.set_ylabel("Temperature (°C)"); ax.set_xlim(0, t_end)
    p = os.path.join(OUT_DIR, f"fig_{name}_inputs_T")
    _finish(fig, ax, p, xlab, headroom=0.25); plt.close(fig); paths.append(p + ".png")

    # flows: sCO2 (input) and salt (model, pump curve)
    fig, ax = plt.subplots(figsize=(10, 7))
    draw_events(ax, events)
    tt, M = d["m_co2"]; ok = (tt >= 0) & (tt <= mdl.t.iloc[-1])
    ax.plot(tt[ok] / 60, M[ok], color="black", marker="o", mfc="white", mec="black", mew=1.6,
            markevery=max(1, ok.sum() // 12), label="sCO$_2$ flow (input)")
    ax.set_ylabel("sCO$_2$ mass flow (kg/s)"); ax.set_xlim(0, t_end)
    ax2 = ax.twinx()
    ax2.plot(mdl.t / 60, mdl.m_salt, color="#008000", ls="-.", lw=2.5, label="Salt flow (model, pump curve)")
    ax2.set_ylabel("Salt mass flow (kg/s)", color="#008000"); ax2.tick_params(axis="y", colors="#008000")
    ax.plot([], [], color="#008000", ls="-.", lw=2.5, label="Salt flow (model, pump curve)")
    ax.set_title(f"Test Run {name}: Mass Flow Rates", pad=10)
    p = os.path.join(OUT_DIR, f"fig_{name}_flows")
    _finish(fig, ax, p, xlab, ncol=1, headroom=0.45, extra_axes=(ax2,)); plt.close(fig); paths.append(p + ".png")
    return paths
