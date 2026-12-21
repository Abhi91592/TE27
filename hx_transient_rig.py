"""
hx_transient_rig.py
===================
Transient validation of the HEAT EXCHANGER ALONE against the rig tests (Sec. 3.3 of the paper).

The HX model (hx.TubeInTube + solver_transient.HXTransient) is driven by the MEASURED HX boundary
conditions only, so the tank, furnace, tape heaters and loop piping are not involved:
    salt inlet T     : TC-2 (Immersion TC 2), a few inches upstream of the HX salt inlet
    salt mass flow   : pump-curve line m = 0.03057 * Hz - 0.0362 kg/s (salt flow is not measured)
                       V1: Hz from the logged pump command (4-20 mA = 0-66.5 Hz); V2/V3: logged step times
    sCO2 inlet T     : TC-3 (Immersion TC 3)
    sCO2 mass flow   : FT-1 Coriolis ("Mass Flow", kg/min)
    sCO2 pressure    : "Upstream Abs Pres" = HX sCO2 OUTLET pressure (orifice just after the HX)
Compared: TC-5 (salt outlet) and TC-4 (sCO2 outlet). Nothing is fitted to these runs.

Start state: the steady HX solution at the measured inputs at t = 0. When the rig is not steady at t = 0
the first minutes carry a start-up error; they are left out of the error metrics (SKIP_S).

Usage:  python hx_transient_rig.py            (all runs)
        python hx_transient_rig.py V1 V3      (some runs)
"""

import os
import sys
import time
import numpy as np
import pandas as pd

from hx import TubeInTube
from loop import HXCoil
from solver_transient import HXTransient
from properties import HitecSalt

# =============================================================
#  Settings
# =============================================================
HZ_TO_KGS = lambda hz: np.maximum(0.03057 * np.asarray(hz, float) - 0.0362, 0.0)   # pump-curve line
U_TC = 2.7                 # K, 95 % uncertainty of one TC used in the paper (Sec. Measurement Uncertainty)
SMOOTH_T_S = 30.0          # s, centred mean on the measured TCs used as inputs (1 K logging steps)
SMOOTH_F_S = 10.0          # s, centred mean on sCO2 flow and pressure (keeps the steps sharp)
SMOOTH_OUT_S = 10.0        # s, centred mean on the measured TC-4 / TC-5 for the comparison
DT_OUT_S = 5.0             # s, model output interval
SUB_SEG = 8                # HX segments per 5 cm cell (grid check 9 Dec: 8 -> 0.07 / 0.11 K vs 16)
OUT_DIR = "hx_transient_results"

# HX geometry: same as Cell 3 / Cell 4 of the steady notebooks
COIL = HXCoil("HX", coils=2, bend_R_in=4.50, straight_in=6.50, length_m=2.585,
              drop_in=3.40, plan_span_in=19.50).coil
L_HX = 2.585

RUNS = {
    # V1, 20 Nov: bare HX shell (h_out = 8.6 W/m2K from C1, room 27 °C).
    # Salt inlet falls 300 -> 231 °C, then rises to 253 °C; salt step 33.4 -> 30.4 Hz at 12:20-12:21;
    # sCO2 steps 0.027 -> 0.023 kg/s at 12:15 and 0.021 -> 0.016 kg/s at 12:44.
    "V1": dict(salt="HX_Test_Run_11_20/Molten_Salt_HX_Test_1120.csv",
               sco2="HX_Test_Run_11_20/sCO2_Test_1120.csv",
               t0="2026-11-20 12:12:00", t1="2026-11-20 13:30:00", skip_s=0.0,
               hz="logged", shell_loss=True, h_out=8.6, T_amb=27.0,
               title="Test Run V1: Salt and sCO$_2$ Flow Steps"),
    # V2, 18 Dec: salt flow steps 25 -> 30 -> 35 Hz (40 Hz step left out: salt flow extrapolated). HX insulated.
    "V2": dict(salt="V2_12_18.csv", sco2="V2_MS_sCO2_Test_12_18.csv",
               t0="2026-12-18 15:30:00", t1="2026-12-18 15:43:00", skip_s=0.0,
               hz=[("2026-12-18 15:00:00", 25.0), ("2026-12-18 15:36:00", 30.0),
                   ("2026-12-18 15:39:30", 35.0), ("2026-12-18 15:43:00", 40.0)],
               shell_loss=False, h_out=8.6, T_amb=27.0,
               title="Test Run V2: Salt Flow Steps"),
    # V3, 18 Dec: salt pump 25 Hz; sCO2 pump 800 -> 900 -> 800 -> 700 -> 500 rpm. HX insulated.
    # Starts 2 min after the fill (salt inlet still falling ~7 K/min); ends at the pump stop (14:34).
    "V3": dict(salt="V3_12_18.csv", sco2="V3_MS_sCO2_Test.csv",
               t0="2026-12-18 14:01:00", t1="2026-12-18 14:34:00", skip_s=0.0,
               hz=[("2026-12-18 13:00:00", 25.0)],
               shell_loss=False, h_out=8.6, T_amb=27.0,
               title="Test Run V3: sCO$_2$ Flow Steps"),
}


# =============================================================
#  Logger files
# =============================================================
def read_logger(path):
    """Logger CSV -> DataFrame with 'clock'. Minute-only timestamps: rows of each minute spread evenly.
    Numbers >= 1000 may be written as "3,999" (pump command): converted to float.
    Raw 11/20 files (unquoted commas shift the columns): repaired by compare.read_logger."""
    if "HX_Test_Run_11_20" in path:
        from compare import read_logger as rl
        df = rl(path).rename(columns={"time": "clock"})
        for c in df.columns:
            if df[c].dtype == object or str(df[c].dtype) == "str":
                if c not in ("clock", "LocalTimestamp", "Timestamp"):
                    df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", "", regex=False), errors="coerce")
        return df
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    ts = df["LocalTimestamp"].astype(str)
    if ts.str.contains("M").any():
        df["clock"] = pd.to_datetime(ts, format="%m/%d/%Y %I:%M:%S %p")
    elif ts.str.count(":").max() >= 2:
        df["clock"] = pd.to_datetime(ts, format="%m/%d/%Y %H:%M:%S")
    else:
        t_min = pd.to_datetime(ts, format="%m/%d/%Y %H:%M")
        n = df.groupby(t_min)["LocalTimestamp"].transform("size")
        k = df.groupby(t_min).cumcount()
        df["clock"] = t_min + pd.to_timedelta(k / n * 60, unit="s")
    for c in df.columns:
        if c not in ("clock", "LocalTimestamp", "Timestamp"):
            df[c] = pd.to_numeric(df[c].str.replace(",", "", regex=False), errors="coerce")
    return df


def _series(df, col, t0, t1, smooth_s, pad_s=300.0):
    """(t [s after t0], value) of one column, centred rolling mean of smooth_s."""
    a, b = t0 - pd.Timedelta(seconds=pad_s), t1 + pd.Timedelta(seconds=pad_s)
    w = df[(df["clock"] >= a) & (df["clock"] <= b)][["clock", col]].dropna()
    w = w.groupby("clock", as_index=False).mean().set_index("clock")[col]
    w = w.rolling(f"{int(smooth_s)}s", center=True).mean()
    return (w.index - t0).total_seconds().to_numpy(), w.to_numpy(float)


def rig_inputs(cfg):
    """Measured HX inputs and outputs of one run, t = 0 at cfg['t0']."""
    s, c = read_logger(cfg["salt"]), read_logger(cfg["sco2"])
    t0, t1 = pd.Timestamp(cfg["t0"]), pd.Timestamp(cfg["t1"])
    d = {"T_salt_in": _series(s, "Immersion TC 2", t0, t1, SMOOTH_T_S),
         "T_co2_in": _series(s, "Immersion TC 3", t0, t1, SMOOTH_T_S),
         "m_co2": _series(c, "Mass Flow", t0, t1, SMOOTH_F_S),
         "P_co2": _series(c, "Upstream Abs Pres", t0, t1, SMOOTH_F_S),
         "TC-5": _series(s, "Immersion TC 5", t0, t1, SMOOTH_OUT_S, pad_s=0.0),
         "TC-4": _series(s, "Immersion TC 4", t0, t1, SMOOTH_OUT_S, pad_s=0.0)}
    d["m_co2"] = (d["m_co2"][0], d["m_co2"][1] / 60.0)            # kg/min -> kg/s
    d["P_co2"] = (d["P_co2"][0], d["P_co2"][1] * 1e5)             # bar -> Pa
    if cfg["hz"] == "logged":                                     # 4-20 mA counts -> Hz
        tt, cnt = _series(s, "Pump Control Out", t0, t1, 5.0)
        d["hz"] = (tt, (cnt - 4000.0) / 16000.0 * 66.5)
    else:                                                         # steps, 10 s ramps (VFD)
        tt, hz = [], []
        for k, (ts, v) in enumerate(cfg["hz"]):
            ti = (pd.Timestamp(ts) - t0).total_seconds()
            if k:
                tt.append(ti); hz.append(hz[-1])
            tt.append(ti + (10.0 if k else 0.0)); hz.append(v)
        tt.append(1e6); hz.append(hz[-1])
        d["hz"] = (np.array(tt), np.array(hz))
    d["m_salt"] = (d["hz"][0], HZ_TO_KGS(d["hz"][1]))
    return d


# =============================================================
#  Model run
# =============================================================
def run_case(name, cfg, verbose=True):
    d = rig_inputs(cfg)
    f = lambda k, t: float(np.interp(t, *d[k]))
    t_end = (pd.Timestamp(cfg["t1"]) - pd.Timestamp(cfg["t0"])).total_seconds()
    P_out0 = f("P_co2", 0.0)

    hx = TubeInTube(inner_od_in=0.500, inner_wall_in=0.065, outer_od_in=1.250, outer_wall_in=0.065,
                    co2_P_MPa=P_out0 / 1e6, co2_P_at="outlet",
                    co2_T_in_C=f("T_co2_in", 0.0), co2_m_kg_s=f("m_co2", 0.0),
                    arrangement="counter", coil_correction=True, salt_coil_correction=True,
                    coil_extent="bends", shell_loss=cfg["shell_loss"], sub_segments=SUB_SEG,
                    co2_roughness=0.0, salt_roughness=0.0)
    hx.solve(f("T_salt_in", 0.0), f("m_salt", 0.0), L_HX, coil=COIL, T_amb=cfg["T_amb"],
             ins_t=0.0, h_out=cfg["h_out"], show=False)
    tr = HXTransient(hx, HitecSalt)
    P_all = d["P_co2"][1]
    dP_lo, dP_hi = np.nanmin(P_all) - P_out0, np.nanmax(P_all) - P_out0
    T_hi = max(np.nanmax(d["T_salt_in"][1]), np.nanmax(d["TC-5"][1])) + 30.0
    T_lo = max(35.0, np.nanmin(d["T_co2_in"][1]) - 10.0)       # stay out of the two-phase region (V3: 7.3 MPa)
    t_tab = time.perf_counter()
    tr.props = __import__("solver_transient").CO2Table(hx.co2, tr.P.min() + dP_lo - 0.2e6,
                                                       tr.P.max() + dP_hi + 0.2e6, T_lo, T_hi, nP=41)
    t_tab = time.perf_counter() - t_tab

    def bc(t):
        return {"T_salt_in": f("T_salt_in", t), "m_salt": f("m_salt", t), "T_co2_in": f("T_co2_in", t),
                "m_co2": f("m_co2", t), "dP_co2": f("P_co2", t) - P_out0}

    t_eval = np.arange(0.0, t_end + 1e-9, DT_OUT_S)
    sol = tr.run(t_end, bc=bc, t_eval=t_eval)

    # outlets and HX duties over time
    k_out = 0                                        # counter-flow: sCO2 leaves at segment 0
    Ts_out, Tc_out, Q_c, Tsurf_min = [], [], [], []
    for j, t in enumerate(sol.t):
        Ts, Tw, To, hc = tr.unpack(sol.y[:, j])
        b = bc(t)
        Tc = tr.props.state_hP(hc[k_out], tr.P[k_out] + b["dP_co2"])[0]
        Ts_out.append(Ts[-1]); Tc_out.append(Tc)
        Q_c.append(b["m_co2"] * (hc[k_out] - tr._h_in(b["T_co2_in"], b["dP_co2"])))
        fl = tr.films(sol.y[:, j], b["m_salt"], b["m_co2"], b["dP_co2"])
        Tsurf_min.append(fl["T_surf"].min())
    r = {"t": sol.t, "TC-5": np.array(Ts_out), "TC-4": np.array(Tc_out), "Q_co2": np.array(Q_c),
         "T_surf_min": np.array(Tsurf_min), "nfev": tr.nfev, "wall": sol.wall_time, "n_ode": tr.n * tr.NV,
         "steady0": (hx.last["T_salt_out"] if "T_salt_out" in hx.last else np.nan)}
    if verbose:
        print(f"{name}: {cfg['t0']} to {cfg['t1'][-8:]} ({t_end / 60:.0f} min), {tr.n} segments x 4 = "
              f"{tr.n * 4} ODEs, sCO2 table {t_tab:.0f} s, run {sol.wall_time:.0f} s, {tr.nfev} rhs calls")
    return r, d


def metrics(r, d, skip_s):
    rows = []
    for k in ("TC-5", "TC-4"):
        tm, Tm = d[k]
        ok = (tm >= skip_s) & (tm <= r["t"][-1]) & np.isfinite(Tm)
        e = np.interp(tm[ok], r["t"], r[k]) - Tm[ok]
        rows.append({"sensor": k, "RMSE [K]": np.sqrt(np.mean(e ** 2)), "mean error [K]": e.mean(),
                     "max |error| [K]": np.abs(e).max(), "within ±U_TC [%]": 100 * np.mean(np.abs(e) <= U_TC),
                     "n": int(ok.sum())})
    return pd.DataFrame(rows)


# =============================================================
#  Figure (project plot style, 15 Dec)
# =============================================================
def plot_case(name, cfg, r, d, save=True):
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.ticker import AutoMinorLocator
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.weight": "bold", "axes.labelweight": "bold",
        "axes.titleweight": "bold", "font.size": 20, "axes.labelsize": "large", "axes.titlesize": "large",
        "legend.fontsize": "medium", "xtick.labelsize": "medium", "ytick.labelsize": "medium",
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "xtick.major.size": 10, "ytick.major.size": 10, "xtick.minor.size": 5, "ytick.minor.size": 5,
        "axes.linewidth": 2.5, "lines.linewidth": 2.5, "lines.markersize": 10,
        "savefig.dpi": 600, "savefig.bbox": "tight"})
    tmin = lambda t: np.asarray(t) / 60.0
    t_end = r["t"][-1]
    fig, (ax, axb) = plt.subplots(2, 1, figsize=(10, 10), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    if cfg["skip_s"] > 0:
        ax.axvspan(0, cfg["skip_s"] / 60, color="0.9", zorder=0, lw=0, label="Start-up (not in metrics)")
    me = max(1, int(len(d["TC-5"][0]) / 10))
    cols = {"TC-5": ("#DC143C", "s", "TC-5, salt outlet"), "TC-4": ("#4169E1", "P", "TC-4, sCO$_2$ outlet")}
    for i, k in enumerate(("TC-5", "TC-4")):
        col, mk, lab = cols[k]
        tm, Tm = d[k]
        ok = (tm >= 0) & (tm <= t_end)
        ax.fill_between(tmin(tm[ok]), Tm[ok] - U_TC, Tm[ok] + U_TC, color=col, alpha=0.15, lw=0, zorder=1)
        ax.plot(tmin(tm[ok]), Tm[ok], color=col, marker=mk, mfc="white", mec=col, mew=1.6,
                markevery=(i * me // 2, me), label=f"{lab}, measured")
        ax.plot(tmin(r["t"]), r[k], color="black", ls="--", lw=2.0, label=f"{lab}, model" if i == 0 else None)
    t2, T2 = d["T_salt_in"]; ok = (t2 >= 0) & (t2 <= t_end)
    ax.plot(tmin(t2[ok]), T2[ok], color="#e6ab02", lw=2.0, label="TC-2, salt inlet (input)")
    ax.plot([], [], color="black", ls="--", lw=2.0, label="1-D model")
    h, l = ax.get_legend_handles_labels()
    keep = [i for i, x in enumerate(l) if x and not x.endswith("model")]
    ax.legend([h[i] for i in keep], [l[i] for i in keep], loc="best", fontsize=15, frameon=True,
              edgecolor="black", fancybox=False, framealpha=1.0).get_frame().set_linewidth(1.2)
    ax.set_title(cfg["title"], pad=10)
    ax.set_ylabel("Temperature (°C)")
    axb.plot(tmin(d["m_co2"][0]), d["m_co2"][1], color="black", marker="o", mfc="white", mec="black",
             mew=1.6, markevery=max(1, len(d["m_co2"][0]) // 10), label="sCO$_2$ flow")
    axb.set_ylabel("sCO$_2$ flow (kg/s)")
    axs = axb.twinx()
    axs.plot(tmin(d["m_salt"][0]), d["m_salt"][1], color="#008000", ls="-.", lw=2.0, label="Salt flow")
    axs.set_ylabel("Salt flow (kg/s)", color="#008000")
    axs.tick_params(axis="y", colors="#008000")
    axb.set_xlabel("Time (min)")
    axb.set_xlim(0, tmin(t_end))
    for a in (ax, axb):
        a.xaxis.set_minor_locator(AutoMinorLocator(2)); a.yaxis.set_minor_locator(AutoMinorLocator(2))
        a.grid(True, which="major", color="0.85", lw=0.8, zorder=0)
    hb, lb = axb.get_legend_handles_labels(); hs, ls_ = axs.get_legend_handles_labels()
    axb.legend(hb + hs, lb + ls_, loc="best", fontsize=15, frameon=True, edgecolor="black", fancybox=False)
    fig.tight_layout()
    if save:
        os.makedirs(OUT_DIR, exist_ok=True)
        p = os.path.join(OUT_DIR, f"fig_HX_transient_{name}")
        fig.savefig(p + ".png"); fig.savefig(p + ".pdf")
    plt.close(fig)


# =============================================================
if __name__ == "__main__":
    names = sys.argv[1:] or list(RUNS)
    os.makedirs(OUT_DIR, exist_ok=True)
    allm = []
    for n in names:
        cfg = RUNS[n]
        r, d = run_case(n, cfg)
        m = metrics(r, d, cfg["skip_s"]); m.insert(0, "run", n)
        print(m.round(2).to_string(index=False))
        print(f"   min salt-side inner-tube surface T: {r['T_surf_min'].min():.1f} °C")
        allm.append(m)
        pd.DataFrame({"t_s": r["t"], "TC5_model": r["TC-5"], "TC4_model": r["TC-4"],
                      "Q_co2_model_W": r["Q_co2"], "T_surf_min_C": r["T_surf_min"]}
                     ).to_csv(os.path.join(OUT_DIR, f"HX_transient_{n}_model.csv"), index=False)
        plot_case(n, cfg, r, d)
    out = pd.concat(allm)
    out.to_csv(os.path.join(OUT_DIR, "HX_transient_metrics.csv"), index=False)
    print(out.round(2).to_string(index=False))
