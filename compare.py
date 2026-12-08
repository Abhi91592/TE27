"""
compare.py
==========
This file compares the rig test data, the 1-D model and the CFD (notebook Cell 10).
It shows one report in the notebook, in the same style as the Cell 8 report, and can save it as a PDF.

    compare_report(res, HX, data_dir="HX_Test_Run_11_20", salt_file=..., sco2_file=...,
                   windows={...}, compare="...", pdf="MS_Loop_test_comparison.pdf")

Columns of the comparison table:
    experiment   Rig CSV files, averaged over a time window
    1-D model    This notebook's `res` (Cell 6) and `HX` (Cell 4)
    CFD          Fluent report files (*.out), averaged over the last n iterations,
                 and the boundary conditions from the Fluent case summary (*.txt)

Sections of the report (each section starts on a new page in the PDF):
    1. Experiment vs 1-D model vs CFD
    2. Model inputs for this window
    3. CFD boundary conditions (from the case summary)

Contents:
    Part 1  Rig data         read_logger, window_stats, measured
    Part 2  Model            model_values
    Part 3  CFD              read_fluent_out, read_fluent_summary, cfd_setup, cfd_values
    Part 4  Report           LAYOUT, _build
    Part 5  Public function  compare_report
"""

import csv
import os
import re
from datetime import datetime

import numpy as np
import pandas as pd
import CoolProp.CoolProp as CP

from properties import HitecSalt
from steady_state_solver import tc_table
from report import _table_text, _kv, _show_notebook, _save_pdf


# =====================================================================
#  DEFAULTS (Cell 10 can change all of them)
# =====================================================================
TIME_COL, TIME_FMT = "LocalTimestamp", "%m/%d/%Y %I:%M:%S %p"

# Model thermocouple <-> logger thermocouple. Model TC names are the Thermocouple pieces in Cell 3.
MODEL_TC = {"Salt, riser (TC-1)":       "TC-1",
            "Salt, HX inlet (TC-2)":    "TC-2",
            "Salt, HX outlet (TC-5)":   "TC-3",
            "Salt, return line (TC-6)": "TC-4"}

# Report name -> logger column (salt logger)
SALT_COLS = {"Tank salt (bath)":         "Bath Temp",
             "Salt, riser (TC-1)":       "Immersion TC 1",
             "Salt, HX inlet (TC-2)":    "Immersion TC 2",
             "Salt, HX outlet (TC-5)":   "Immersion TC 5",
             "Salt, return line (TC-6)": "Immersion TC 6",
             "sCO2, HX inlet (TC-3)":    "Immersion TC 3",
             "sCO2, HX outlet (TC-4)":   "Immersion TC 4"}

# Fluent report name -> file
CFD_FILES = {
    "salt-inlet-enthalpy":     "salt-inlet-enthalpy-rfile.out",       # J/kg
    "salt-outlet-enthalpy":    "salt-outlet-enthalpy-rfile.out",      # J/kg
    "salt-outlet-temperature": "salt-outlet-temperature-rfile.out",   # K
    "salt-inlet-pressure":     "salt-inlet-pressure-rfile.out",       # Pa
    "sco2-inlet-enthalpy":     "sco2-inlet-enthalpy-rfile.out",       # J/kg
    "sco2-outlet-enthalpy":    "sco2-outlet-enthalpy-rfile.out",      # J/kg
    "sco2-outlet-temperature": "sco2-outlet-temperature-rfile.out",   # K
    "sco2-inlet-pressure":     "sco2-inlet-pressure-rfile.out",       # Pa
}
CFD_ZONES = {"salt_in": "salt_inlet", "salt_out": "salt_outlet",
             "sco2_in": "sco2_inlet", "sco2_out": "sco2_outlet"}
CFD_SALT_MATERIAL = "hitec"
CFD_STEEL_MATERIAL = "stainless-steel-316-annealed"
# Used only if the summary file or a value in it is missing
CFD_FALLBACK = {"m_salt": 0.893, "T_salt_in_K": 504.66, "P_salt_out": 0.0,
                "m_sco2": 0.0207, "T_sco2_in_K": 330.15, "P_sco2_out": None, "cp_salt": 1560.0}


# =====================================================================
#  PART 1 - RIG DATA
# =====================================================================
def read_logger(path, split_col="Pump Control Out"):
    """Read a logger CSV. Some rows have a comma inside `split_col` (e.g. "3,999"), which adds a
    field; those extra fields are joined back into `split_col` so the later columns stay aligned."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        r = csv.reader(f)
        head = [h.strip() for h in next(r)]
        k = head.index(split_col) if split_col in head else None
        rows = []
        for x in r:
            if len(x) > len(head) and k is not None:
                n_after = len(head) - k - 1
                x = x[:k] + [",".join(x[k:len(x) - n_after])] + x[len(x) - n_after:]
            if len(x) == len(head):
                rows.append(x)
    d = pd.DataFrame(rows, columns=head)
    d["time"] = pd.to_datetime(d[TIME_COL], format=TIME_FMT)
    for c in head:
        if c not in ("Timestamp", TIME_COL, split_col):
            d[c] = pd.to_numeric(d[c].replace("NULL", np.nan), errors="coerce")
    return d


def window_stats(d, t0, t1, cols):
    """Mean, standard deviation and number of samples of `cols` between t0 and t1 (both included)."""
    w = d[(d["time"] >= pd.Timestamp(t0)) & (d["time"] <= pd.Timestamp(t1))]
    if w.empty:
        raise ValueError(f"No data between {t0} and {t1} (file covers {d['time'].min()} to {d['time'].max()})")
    return w[cols].mean(), w[cols].std(), len(w)


def h_co2(T_C, P_Pa):
    return CP.PropsSI("H", "T", T_C + 273.15, "P", P_Pa, "CO2")


def measured(salt, sco2, t0, t1, extra_salt=(), extra_sco2=()):
    """Averages of the needed channels over one window."""
    extra_salt, extra_sco2 = list(extra_salt), list(extra_sco2)
    sm, _, ns = window_stats(salt, t0, t1, list(SALT_COLS.values()) + extra_salt)
    cm, _, nc = window_stats(sco2, t0, t1, ["Mass Flow", "Upstream Abs Pres"] + extra_sco2)
    m = {name: sm[col] for name, col in SALT_COLS.items()}
    m["Salt ΔT across HX (TC-2 − TC-5)"] = sm["Immersion TC 2"] - sm["Immersion TC 5"]
    m["sCO2 ΔT across HX (TC-4 − TC-3)"] = sm["Immersion TC 4"] - sm["Immersion TC 3"]
    m["Salt mass flow [kg/s]"] = np.nan                                   # not measured
    m["sCO2 mass flow [kg/s]"] = cm["Mass Flow"] / 60                     # kg/min -> kg/s
    m["sCO2 inlet pressure [MPa]"] = cm["Upstream Abs Pres"] / 10         # bar -> MPa
    P = cm["Upstream Abs Pres"] * 1e5
    m["HX duty, sCO2 side [kW]"] = m["sCO2 mass flow [kg/s]"] * (h_co2(sm["Immersion TC 4"], P)
                                                                - h_co2(sm["Immersion TC 3"], P)) / 1e3
    for c in extra_salt:
        m[c] = sm[c]
    for c in extra_sco2:
        m[c] = cm[c]
    m["Samples (salt / sCO2)"] = f"{ns} / {nc}"
    return m


# =====================================================================
#  PART 2 - MODEL
# =====================================================================
def model_values(res, hx, model_tc=None):
    """Model values from `res` (Cell 6) and the HX model (Cell 4). {} if the model is not solved."""
    if res is None or hx is None or getattr(hx, "last", None) is None:
        print("Model not solved yet (run Cells 1-6): model column left empty.")
        return {}
    model_tc = MODEL_TC if model_tc is None else model_tc
    tc = tc_table(res).set_index("measurement point")["predicted salt T [°C]"]
    d = hx.last
    v = {"Tank salt (bath)": res["T_tank"]}
    for name, model_name in model_tc.items():
        v[name] = float(tc[model_name]) if model_name in tc.index else np.nan
    v["sCO2, HX inlet (TC-3)"] = d["T_co2_in"]
    v["sCO2, HX outlet (TC-4)"] = d["T_co2_out"]
    v["Salt ΔT across HX (TC-2 − TC-5)"] = v["Salt, HX inlet (TC-2)"] - v["Salt, HX outlet (TC-5)"]
    v["sCO2 ΔT across HX (TC-4 − TC-3)"] = d["T_co2_out"] - d["T_co2_in"]
    v["Salt mass flow [kg/s]"] = res["m"]
    v["sCO2 mass flow [kg/s]"] = getattr(hx, "mc", np.nan)
    v["sCO2 inlet pressure [MPa]"] = d["P_co2_in"] / 1e6
    v["HX duty, sCO2 side [kW]"] = d["duty_W"] / 1e3
    v["HX duty, salt side [kW]"] = d["m_salt"] * HitecSalt.CP * (d["T_salt_in"] - d["T_salt_out"]) / 1e3
    v["Salt ΔP, HX annulus [kPa]"] = d["dp_salt"] / 1e3
    v["sCO2 ΔP, HX [kPa]"] = d["dp_co2"] / 1e3
    return v


# =====================================================================
#  PART 3 - CFD
# =====================================================================
def read_fluent_out(path):
    """Fluent report file: line 1 name, line 2-3 headers, then 'iteration value' rows."""
    rows = []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) >= 2 and p[0].isdigit():
                rows.append((int(p[0]), float(p[1])))
    return pd.DataFrame(rows, columns=["iteration", "value"])


def read_fluent_summary(path):
    """Fluent case summary (/report/summary): boundary-zone types and conditions, and material
    properties. Returns {"zones": {zone: {"type": .., condition: value}},
                         "materials": {material: {property: (method, values)}}}."""
    out = {"zones": {}, "materials": {}}
    if not path or not os.path.exists(path):
        return out
    lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    section, mat, zone, in_setup = None, None, None, False
    for i, line in enumerate(lines):
        t = line.strip()
        nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
        if t and not line.startswith(" ") and nxt.startswith("---"):      # section heading
            section, mat, zone, in_setup = t, None, None, False
            continue
        if not t or t.startswith("---"):
            continue
        cols = re.split(r"\s{2,}", t)
        if section == "Material Properties":
            if t.startswith("Material:"):
                mat = t.split(":", 1)[1].split("(")[0].strip()
                out["materials"][mat] = {}
            elif mat and len(cols) >= 3 and cols[0] != "Property" and line.startswith("      "):
                out["materials"][mat][cols[0]] = (cols[2], cols[3] if len(cols) > 3 else "")
        elif section == "Boundary Conditions":
            if t == "Setup Conditions":
                in_setup = True
            elif not in_setup and len(cols) == 3 and cols[1].isdigit():   # zone list: name id type
                out["zones"].setdefault(cols[0], {})["type"] = cols[2]
            elif in_setup and len(cols) == 1 and t in out["zones"]:
                zone = t
            elif in_setup and zone and len(cols) == 2 and cols[0] != "Condition":
                out["zones"][zone][cols[0]] = cols[1]
    return out


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def cfd_setup(summary_path, zones=None, fallback=None,
              salt_material=CFD_SALT_MATERIAL, steel_material=CFD_STEEL_MATERIAL):
    """Boundary conditions and material values for the CFD column (from the case summary)."""
    zones = CFD_ZONES if zones is None else zones
    fallback = CFD_FALLBACK if fallback is None else fallback
    sm = read_fluent_summary(summary_path)
    z = lambda key, cond: _num(sm["zones"].get(zones[key], {}).get(cond))
    bc = {"m_salt":      z("salt_in",  "Mass Flow Rate [kg/s]"),
          "T_salt_in_K": z("salt_in",  "Total Temperature [K]"),
          "P_salt_out":  z("salt_out", "Gauge Pressure [Pa]"),
          "m_sco2":      z("sco2_in",  "Mass Flow Rate [kg/s]"),
          "T_sco2_in_K": z("sco2_in",  "Total Temperature [K]"),
          "P_sco2_out":  z("sco2_out", "Gauge Pressure [Pa]")}
    cp = sm["materials"].get(salt_material, {}).get("Cp (Specific Heat)")
    bc["cp_salt"] = _num(cp[1]) if cp and cp[0] == "constant" else None
    bc["source"] = {k: ("summary" if v is not None else "fallback") for k, v in bc.items()}
    for k in list(bc["source"]):
        if bc[k] is None:
            bc[k] = fallback.get(k)
    # Steel thermal conductivity at 500 K (check: 316 SS is about 17 W/m-K)
    k_st = sm["materials"].get(steel_material, {}).get("Thermal Conductivity")
    bc["k_steel_500K"] = None
    if k_st:
        c = [float(x) for x in k_st[1].split()]
        bc["k_steel_500K"] = c[0] if k_st[0] == "constant" else sum(ci * 500.0 ** i for i, ci in enumerate(c))
    bc["zone_types"] = {k: sm["zones"].get(n, {}).get("type", "not found") for k, n in zones.items()}
    return bc


def cfd_values(bc, cfd_dir, files=None, n_last=100, p_operating=101325.0, p_is_gauge=True,
               h_ref_K=298.15, override=None):
    """CFD values for the table: report files averaged over the last n_last iterations,
    and the boundary conditions `bc` from cfd_setup()."""
    files = CFD_FILES if files is None else files
    avg = {}
    for name, fname in files.items():
        path = os.path.join(cfd_dir, fname)
        if os.path.exists(path):
            avg[name] = read_fluent_out(path)["value"].iloc[-n_last:].mean()
    g, nan = avg.get, np.nan
    val = lambda x: nan if x is None else x
    P_abs = lambda p: p + (p_operating if p_is_gauge else 0.0)
    v = {}
    v["Salt, HX inlet (TC-2)"] = (g("salt-inlet-enthalpy") / bc["cp_salt"] + h_ref_K - 273.15
                                  if g("salt-inlet-enthalpy") is not None else val(bc["T_salt_in_K"]) - 273.15)
    v["Salt, HX outlet (TC-5)"] = g("salt-outlet-temperature", nan) - 273.15
    v["sCO2, HX inlet (TC-3)"] = val(bc["T_sco2_in_K"]) - 273.15
    v["sCO2, HX outlet (TC-4)"] = g("sco2-outlet-temperature", nan) - 273.15
    v["Salt ΔT across HX (TC-2 − TC-5)"] = v["Salt, HX inlet (TC-2)"] - v["Salt, HX outlet (TC-5)"]
    v["sCO2 ΔT across HX (TC-4 − TC-3)"] = v["sCO2, HX outlet (TC-4)"] - v["sCO2, HX inlet (TC-3)"]
    v["Salt mass flow [kg/s]"] = val(bc["m_salt"])
    v["sCO2 mass flow [kg/s]"] = val(bc["m_sco2"])
    v["sCO2 inlet pressure [MPa]"] = P_abs(g("sco2-inlet-pressure", nan)) / 1e6
    v["HX duty, sCO2 side [kW]"] = val(bc["m_sco2"]) * (g("sco2-outlet-enthalpy", nan) - g("sco2-inlet-enthalpy", nan)) / 1e3
    v["HX duty, salt side [kW]"] = val(bc["m_salt"]) * (g("salt-inlet-enthalpy", nan) - g("salt-outlet-enthalpy", nan)) / 1e3
    v["Salt ΔP, HX annulus [kPa]"] = (g("salt-inlet-pressure", nan) - val(bc["P_salt_out"])) / 1e3
    v["sCO2 ΔP, HX [kPa]"] = (g("sco2-inlet-pressure", nan) - val(bc["P_sco2_out"])) / 1e3
    v.update(override or {})
    return v


# =====================================================================
#  PART 4 - REPORT
# =====================================================================
# (row name, unit, decimals, group)
LAYOUT = [
    ("Tank salt (bath)",                "°C",    2, "TEMPERATURES"),
    ("Salt, riser (TC-1)",              "°C",    2, "TEMPERATURES"),
    ("Salt, HX inlet (TC-2)",           "°C",    2, "TEMPERATURES"),
    ("Salt, HX outlet (TC-5)",          "°C",    2, "TEMPERATURES"),
    ("Salt, return line (TC-6)",        "°C",    2, "TEMPERATURES"),
    ("sCO2, HX inlet (TC-3)",           "°C",    2, "TEMPERATURES"),
    ("sCO2, HX outlet (TC-4)",          "°C",    2, "TEMPERATURES"),
    ("Salt ΔT across HX (TC-2 − TC-5)", "°C",    2, "TEMPERATURES"),
    ("sCO2 ΔT across HX (TC-4 − TC-3)", "°C",    2, "TEMPERATURES"),
    ("Salt mass flow [kg/s]",           "kg/s",  4, "FLOWS AND PRESSURE"),
    ("sCO2 mass flow [kg/s]",           "kg/s",  5, "FLOWS AND PRESSURE"),
    ("sCO2 inlet pressure [MPa]",       "MPa",   4, "FLOWS AND PRESSURE"),
    ("HX duty, sCO2 side [kW]",         "kW",    3, "HEAT EXCHANGER"),
    ("HX duty, salt side [kW]",         "kW",    3, "HEAT EXCHANGER"),
    ("Salt ΔP, HX annulus [kPa]",       "kPa",   2, "HEAT EXCHANGER"),
    ("sCO2 ΔP, HX [kPa]",               "kPa",   2, "HEAT EXCHANGER"),
]


def _label(name, unit):
    base = name.split(" [")[0]
    return f"{base} [{unit}]" if unit else base


def _fmt(v, d):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    if abs(v) < 0.5 * 10 ** -d:          # no "-0.00"
        v = 0.0
    return f"{v:.{d}f}"


def _build(title, salt_file, sco2_file, salt, sco2, window_name, t0, t1, m, mod, cfd, bc, res,
           cfd_label, summary_name, p_operating, p_is_gauge, extra):
    layout = LAYOUT + [(c, "", 2, "EXTRA CHANNELS") for c in extra]
    # Values marked in brackets
    tags = {("experiment", "Salt mass flow [kg/s]"):   "estimated",
            ("experiment", "HX duty, salt side [kW]"): "calculated"}

    def cell(col, name, v, d):
        txt = _fmt(v, d)
        tag = tags.get((col, name))
        return f"{txt} ({tag})" if txt and tag else txt

    doc = [("h1", title),
           ("text", f"Generated {datetime.now():%Y-%m-%d %H:%M}.\n"
                    f"Salt file: {salt_file}  ({salt['time'].min():%Y-%m-%d %H:%M:%S} to {salt['time'].max():%H:%M:%S})\n"
                    f"sCO2 file: {sco2_file}  ({sco2['time'].min():%Y-%m-%d %H:%M:%S} to {sco2['time'].max():%H:%M:%S})\n"
                    f"Window: {window_name}   ({t0} to {t1}, {m['Samples (salt / sCO2)']} samples salt / sCO2)")]

    # ---- 1. Comparison ----
    doc.append(("h2", f"1. Experiment vs 1-D model{' vs CFD' if cfd else ''}:  {window_name}"))
    for group in dict.fromkeys(g for *_, g in layout):
        rows = []
        for name, unit, d, g in layout:
            if g != group:
                continue
            me, mo, cf = m.get(name, np.nan), mod.get(name, np.nan), float(cfd.get(name, np.nan))
            if all(isinstance(x, float) and np.isnan(x) for x in (me, mo, cf)):
                continue
            r = {"quantity": _label(name, unit), "experiment": cell("experiment", name, me, d),
                 "1-D model": cell("1-D model", name, mo, d)}
            if cfd:
                r[cfd_label] = cell(cfd_label, name, cf, d)
            rows.append(r)
        if rows:
            doc.append(("text", _table_text(group, pd.DataFrame(rows), None)))

    # ---- 2. Model inputs that match this window ----
    op = (f"{res['hz']:.1f} Hz, tank {res['T_tank']:.2f} °C" if res is not None and res.get("hz") is not None
          else "not solved")
    doc.append(("h2", "2. Model inputs for this window (Cells 2 and 4)"))
    doc.append(("text", _kv([("SET THESE", [
        ("T_TANK", f"{m['Tank salt (bath)']:.2f}       # bath, °C"),
        ("co2_P_MPa", f"{m['sCO2 inlet pressure [MPa]']:.3f}        # with co2_P_at = \"inlet\""),
        ("co2_T_in_C", f"{m['sCO2, HX inlet (TC-3)']:.2f}"),
        ("co2_m_kg_s", f"{m['sCO2 mass flow [kg/s]']:.5f}")]),
        ("MODEL SHOWN ABOVE", [("Last solve (Cell 6)", op)])])))

    # ---- 3. CFD boundary conditions ----
    if bc:
        f = lambda x, d: "" if x is None else f"{x:.{d}f}"
        src = lambda k: "" if bc["source"].get(k) == "summary" else "   (not in summary: fallback value)"
        P_abs = lambda p: None if p is None else (p + p_operating if p_is_gauge else p) / 1e6
        T_C = lambda T: None if T is None else T - 273.15
        zt, zn = bc["zone_types"], bc["zone_names"]
        doc.append(("h2", f"3. CFD boundary conditions ({summary_name})"))
        doc.append(("text", _kv([
            ("SALT", [
                (f"{zn['salt_in']} ({zt['salt_in']})",
                 f"{f(bc['m_salt'], 4)} kg/s, {f(bc['T_salt_in_K'], 2)} K = {f(T_C(bc['T_salt_in_K']), 2)} °C"
                 + src("m_salt")),
                (f"{zn['salt_out']} ({zt['salt_out']})",
                 f"{f(bc['P_salt_out'], 0)} Pa gauge = {f(P_abs(bc['P_salt_out']), 4)} MPa abs" + src("P_salt_out")),
                ("cp (constant)", f"{f(bc['cp_salt'], 1)} J/kg·K" + src("cp_salt"))]),
            ("sCO2", [
                (f"{zn['sco2_in']} ({zt['sco2_in']})",
                 f"{f(bc['m_sco2'], 5)} kg/s, {f(bc['T_sco2_in_K'], 2)} K = {f(T_C(bc['T_sco2_in_K']), 2)} °C"
                 + src("m_sco2")),
                (f"{zn['sco2_out']} ({zt['sco2_out']})",
                 f"{f(bc['P_sco2_out'], 0)} Pa gauge = {f(P_abs(bc['P_sco2_out']), 4)} MPa abs" + src("P_sco2_out"))]),
            ("OTHER", [
                ("Operating pressure (set in Cell 10)", f"{p_operating:.0f} Pa"),
                ("Steel k at 500 K", f"{f(bc['k_steel_500K'], 1)} W/m·K   (316 SS is about 17)")]),
        ])))
    return doc


# =====================================================================
#  PART 5 - PUBLIC FUNCTION
# =====================================================================
def compare_report(res=None, hx=None, data_dir="HX_Test_Run_11_20",
                   salt_file="Molten_Salt_HX_Test_1120.csv", sco2_file="sCO2_Test_1120.csv",
                   windows=None, compare=None, extra_salt=(), extra_sco2=(), model_tc=None,
                   cfd_files=None, cfd_dir=None, cfd_n_last=100, cfd_summary=None, cfd_zones=None,
                   cfd_p_operating=101325.0, cfd_p_is_gauge=True, cfd_h_ref_K=298.15,
                   cfd_fallback=None, cfd_override=None, cfd_label="CFD",
                   pdf=None, title="UCF Molten Salt Loop — Test vs Model vs CFD"):
    """Show the test vs model vs CFD report. If you give a PDF file name, also save a PDF.

    Arguments:
        res, hx          The result of solve_steady (Cell 6) and the HX model (Cell 4). None = no model column.
        data_dir         Folder with the rig CSV files (and, by default, the CFD files).
        salt_file        Salt logger CSV (immersion/surface TCs, bath, furnace).
        sco2_file        sCO2 logger CSV (mass flow, upstream pressure, ...).
        windows          {name: (start, end)} time windows, local time, both ends included.
        compare          The window shown in the table (default: the first one).
        extra_salt/sco2  Extra logger columns to show (exact CSV column names).
        model_tc         Logger TC name -> model TC name (default MODEL_TC).
        cfd_files        Fluent report name -> *.out file (default CFD_FILES). {} = no CFD column.
        cfd_dir          Folder of the CFD files (default data_dir).
        cfd_n_last       Number of last iterations averaged.
        cfd_summary      Fluent case summary file (*.txt) in cfd_dir, for the boundary conditions.
        cfd_zones        Boundary zone names in the summary (default CFD_ZONES).
        cfd_p_operating  Fluent operating pressure [Pa] (not in the summary).
        cfd_p_is_gauge   True: Fluent pressures are gauge.
        cfd_h_ref_K      Fluent enthalpy reference temperature [K].
        cfd_fallback     Values used if the summary is missing (default CFD_FALLBACK).
        cfd_override     Typed values that replace CFD values, e.g. {"sCO2 ΔP, HX [kPa]": 2.1}.
        pdf              The PDF file name, for example "MS_Loop_test_comparison.pdf". None = no PDF.
        title            The title of the document.

    The result is a dict with the values of each column and the CFD boundary conditions.
    """
    if not windows:
        raise ValueError("Give at least one time window: windows={name: (start, end)}")
    compare = compare or next(iter(windows))
    cfd_files = CFD_FILES if cfd_files is None else cfd_files
    cfd_dir = data_dir if cfd_dir is None else cfd_dir

    # 1. Rig data, model and CFD values
    salt = read_logger(os.path.join(data_dir, salt_file))
    sco2 = read_logger(os.path.join(data_dir, sco2_file))
    t0, t1 = windows[compare]
    m = measured(salt, sco2, t0, t1, extra_salt, extra_sco2)
    mod = model_values(res, hx, model_tc)

    bc, cfd = None, {}
    if cfd_files:
        summary_path = os.path.join(cfd_dir, cfd_summary) if cfd_summary else None
        if summary_path and not os.path.exists(summary_path):
            print(f"CFD summary not found: {summary_path} (fallback values used)")
        bc = cfd_setup(summary_path, cfd_zones, cfd_fallback)
        bc["zone_names"] = CFD_ZONES if cfd_zones is None else cfd_zones
        cfd = cfd_values(bc, cfd_dir, cfd_files, cfd_n_last, cfd_p_operating, cfd_p_is_gauge,
                         cfd_h_ref_K, cfd_override)

    # Salt flow is not measured: the experiment column uses the model's pump/loop flow (estimated)
    # and the salt-side duty from it, cp and the measured ΔT (calculated).
    m["Salt mass flow [kg/s]"] = mod.get("Salt mass flow [kg/s]", np.nan)
    m["HX duty, salt side [kW]"] = m["Salt mass flow [kg/s]"] * HitecSalt.CP * m["Salt ΔT across HX (TC-2 − TC-5)"] / 1e3

    # 2. Build the document, show it, and save the PDF
    doc = _build(title, salt_file, sco2_file, salt, sco2, compare, t0, t1, m, mod, cfd, bc, res,
                 cfd_label, cfd_summary, cfd_p_operating, cfd_p_is_gauge, list(extra_salt) + list(extra_sco2))
    _show_notebook(doc)
    if pdf:
        print(f"Saved: {_save_pdf(doc, pdf, title)}")
    return {"experiment": m, "model": mod, "cfd": cfd, "cfd_bc": bc, "doc": doc, "window": (compare, t0, t1)}
