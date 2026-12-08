"""
report.py
=========
This file makes one report with all the results (notebook Cell 8).
The report has the layout of a typed document:
bold section headings, tables in a typewriter (monospace) font, and the plots between them.
The notebook shows the report. If you give a file name, the function also saves it as a PDF.

    full_report(loop, res, pr, hx, ..., pdf="MS_Loop_report.pdf")

Sections of the report (each section starts on a new page in the PDF):
    1. Summary              Operating point, thermocouples, heat balance, HX, pressure, checks
    2. Loop layout          Drawing, tube, heights, tank and salt
    3. Pump and flow        Operating point, fill frequency, flow at each VFD frequency
    4. Temperatures         Temperatures at the thermocouples, range, temperature plot
    5. Heat exchanger       Geometry, boundary conditions, results, heat transfer, HX plot
    6. Pressure             Pressure budget, pressure levels, pressure plot
    7. Steady state         Test vs 1-D model vs CFD at one quasi-steady window (comparison=, from compare_report)
    8. Transient            Test vs 1-D transient model: run, plots, errors, freeze margin (transient=)
    Appendix A / B          Temperatures / pressures for each segment (show_segments=True)

How the report gets the results:
    The report does not calculate the results again.
    It runs the usual display functions (show(), print() and plt.show()) in capture mode.
    Capture mode keeps their tables, text and figures in a list. The report uses that list.

Contents:
    Part 1  Capture          _capture, _table_text
    Part 2  Build            Text formats (tC, tCC, dT, pG, dP, pA), _kv, _figs, _checks, _build
    Part 3  Notebook         _show_notebook
    Part 4  PDF              _save_pdf
    Part 5  Public function  full_report
"""

import contextlib
import datetime
import io
import os

import numpy as np
import pandas as pd

# common gives _CAPTURE (capture mode), the unit constants and show().
import common
from common import INCH
from steady_state_solver import plot_temperatures
from pressure import plot_pressure


# =====================================================================
#  PART 1 - CAPTURE: KEEP THE TABLES, TEXT AND FIGURES OF THE USUAL FUNCTIONS
# =====================================================================
# A "block" is one item of the document. There are four types of block:
#     ("h1", text)                      Title of the document
#     ("h2", text)                      Heading of a section
#     ("text", text)                    Typed text (tables and lists)
#     ("img", png_bytes)                Figure, as a PNG image
#     ("table", title, df, formats)     Table from show(). _build changes it into "text".
@contextlib.contextmanager
def _capture(blocks):
    """Capture the output of show(), print() and plt.show(), and keep it in blocks.

    Use it with "with":
        with _capture(blocks) as flush:
            ...                # Call the usual functions here.
            flush()            # Move the tables and text into blocks now.
    While the with block runs:
        show() tables do not show. They go into blocks.
        print() text does not show. It goes into blocks.
        plt.show() figures do not show. They go into blocks as PNG images.
    At the end, the function puts back the usual behaviour, also if an error occurs.
    """
    import matplotlib.pyplot as plt
    # tables is the list that show() fills in capture mode (common._CAPTURE).
    tables = []
    # Keep the usual plt.show and _CAPTURE. The "finally" block puts them back.
    old_show, old_cap = plt.show, common._CAPTURE
    common._CAPTURE = tables
    # out is a text buffer. print() writes into it. It does not write to the screen.
    out = io.StringIO()

    # Move the text from the buffer into blocks. Then make the buffer empty.
    def flush_text():
        t = out.getvalue().strip()
        if t:
            blocks.append(("text", t))
        out.seek(0)
        out.truncate()

    # This function replaces plt.show().
    # It keeps each open figure as a PNG image (150 dpi, white background) and closes the figure.
    # First, it moves the tables and the text that come before the figure.
    # Thus, the blocks stay in the correct sequence.
    def grab_figs(*a, **k):
        flush_tables()
        flush_text()
        for n in plt.get_fignums():
            fig = plt.figure(n)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white")
            blocks.append(("img", buf.getvalue()))
            plt.close(fig)

    # Move the captured tables into blocks, in sequence.
    def flush_tables():
        while tables:
            _, title, df, fmt = tables.pop(0)
            blocks.append(("table", title, df, fmt))

    # Start the capture: replace plt.show, and send the print() text to the buffer.
    plt.show = grab_figs
    try:
        with contextlib.redirect_stdout(out):
            # The with block gets a flush function. Call it to move the tables and the text into blocks now.
            yield lambda: (flush_tables(), flush_text())
        # At the end, move all the remaining tables, text and figures into blocks.
        flush_tables()
        flush_text()
        grab_figs()
    # Always put back the usual plt.show and _CAPTURE, also if an error occurs.
    finally:
        plt.show, common._CAPTURE = old_show, old_cap


def _table_text(title, df, fmt):
    """Change a table into typewriter text.

    Numbers are aligned to the right. Text is aligned to the left.
    The title has a line of dashes below it.
    The units "[..]" of each column go on a second header line. This keeps the table narrow.
    A table with only the columns "item" and "value" has no header lines.
    """
    # Step 1 - Apply the number formats. A missing value becomes empty text.
    d = df.copy()
    for col, f in (fmt or {}).items():
        if col in d:
            d[col] = d[col].map(lambda v, f=f: "" if pd.isna(v) else f.format(v))
    d = d.astype(object).where(pd.notna(d), "")
    # Step 2 - Divide each column name into a name and a unit.
    # Example: "flow [L/min]" gives "flow" (first header line) and "[L/min]" (second header line).
    cols = [str(c) for c in d.columns]
    head1, head2 = [], []
    for c in cols:
        if " [" in c and c.endswith("]"):
            name, unit = c.rsplit(" [", 1)
            head1.append(name)
            head2.append("[" + unit)
        else:
            head1.append(c)
            head2.append("")
    # Step 3 - Change each cell into text. Find the width of each column.
    cells = [[str(v) for v in row] for row in d.itertuples(index=False)]
    w = [max([len(head1[i]), len(head2[i])] + [len(r[i]) for r in cells]) for i in range(len(cols))]

    # Step 4 - Find the number columns.
    # A number column contains only numbers or empty cells, and at least one number.
    # Number columns are aligned to the right. Text columns are aligned to the left.
    def is_num(s):
        try:
            float(s.replace(",", "").replace("+", "").replace("%", "").strip() or "x")
            return True
        except ValueError:
            return False
    num = [all(is_num(r[i]) or r[i] == "" for r in cells) and any(r[i] for r in cells)
           for i in range(len(cols))]
    just = lambda s, i: s.rjust(w[i]) if num[i] else s.ljust(w[i])
    # Step 5 - Make the lines: title, dashes, header lines, dashes and the rows.
    lines = []
    if title:
        lines += [title, "-" * len(title)]
    if cols != ["item", "value"]:                                 # 2-column summaries need no header
        lines.append("  ".join(just(c, i) for i, c in enumerate(head1)).rstrip())
        if any(head2):
            lines.append("  ".join(just(c, i) for i, c in enumerate(head2)).rstrip())
        lines.append("  ".join("-" * w[i] for i in range(len(cols))))
    lines += ["  ".join(just(v, i) for i, v in enumerate(r)).rstrip() for r in cells]
    return "\n".join(lines)


# =====================================================================
#  PART 2 - BUILD THE DOCUMENT
# =====================================================================
# The values come directly from the results (res, pr, hx).
# This part does not calculate the model again.
# ---- 2.1  Units and text formats -------------------------------------------
# Each format function gives a value as text, in more than one unit.
PSI = 6894.757                          # Pa per psi


def tC(T, p=2):
    """Give a temperature as text, in °C and K.

    Example: tC(300) gives "300.00 °C (573.15 K)". p is the number of decimals.
    """
    return f"{T:.{p}f} °C ({T + 273.15:.{p}f} K)"


def tCC(T1, T2, p=2):
    """Give an inlet and an outlet temperature as text, in °C and K.

    Example: tCC(300, 290) gives "300.00 -> 290.00 °C  (573.15 -> 563.15 K)".
    """
    return f"{T1:.{p}f} -> {T2:.{p}f} °C  ({T1 + 273.15:.{p}f} -> {T2 + 273.15:.{p}f} K)"


def dT(x, p=2):
    """Give a temperature difference as text.

    A temperature difference has the same value in °C and in K.
    Example: dT(10) gives "10.00 °C = 10.00 K".
    """
    return f"{x:.{p}f} °C = {x:.{p}f} K"


def pG(P):
    """Give a gauge pressure [Pa] as text, in kPa g, Pa g and psig.

    Example: pG(1500) gives "+1.50 kPa g = +1,500 Pa g = +0.218 psig".
    """
    return f"{P/1e3:+.2f} kPa g = {P:+,.0f} Pa g = {P/PSI:+.3f} psig"


def dP(P):
    """Give a pressure difference [Pa] as text, in kPa, Pa and psi.

    Example: dP(1500) gives "1.50 kPa = 1,500 Pa = 0.218 psi".
    """
    return f"{P/1e3:.2f} kPa = {P:,.0f} Pa = {P/PSI:.3f} psi"


def pA(P):
    """Give an absolute pressure [Pa] as text, in MPa, Pa and psia.

    Example: pA(101325) gives "0.1013 MPa = 101,325 Pa = 14.7 psia".
    """
    return f"{P/1e6:.4f} MPa = {P:,.0f} Pa = {P/PSI:,.1f} psia"


# ---- 2.2  Helpers ------------------------------------------------------------
def _kv(groups, width=None):
    """Make a two-column block of typed text (item and value).

    groups is a list of groups. Each group has a title and a list of rows:
        [("GROUP TITLE", [(item, value), (item, value), ...]), ...]
    Each group title has a line of dashes below it.
    An empty line separates the groups.
    width is the width of the item column. If you do not give it,
    the function uses the longest item + 3 spaces.
    """
    # Find the width of the item column.
    items = [k for _, rows in groups for k, _ in rows]
    w = width or (max(len(k) for k in items) + 3 if items else 20)
    out = []
    # Write each group: an empty line before it (not before the first group), the title,
    # the dashes and the rows.
    for title, rows in groups:
        if out:
            out.append("")
        if title:
            out += [title, "-" * len(title)]
        out += [f"{k:<{w}}{v}" for k, v in rows]
    return "\n".join(out)


def _figs(*calls):
    """Run the plot functions and give their figures as PNG blocks.

    calls is one or more functions without arguments (for example, loop.draw).
    The function keeps only the figures. It removes the tables and the text.
    """
    blocks = []
    with _capture(blocks) as flush:
        for c in calls:
            c()
            flush()
    # Keep only the image blocks.
    return [b for b in blocks if b[0] == "img"]


def _checks(loop, res, pr):
    """Make the list of checks for the summary.

    Each check is a pair: ("OK" or "CHECK", text).
    "CHECK" means that you must examine the item.
    """
    out = []
    # Check 1 - The thermal solver converged.
    if res is not None:
        out.append(("OK" if res["converged"] else "CHECK",
                    f"thermal solver {'converged' if res['converged'] else 'did NOT converge'} "
                    f"({res['iterations']} iterations)"))
        # Check 2 - The coldest wall is not near the freezing point of the salt (margin 20 °C).
        salt = loop.salt
        if res["Tw"].min() < salt.T_FREEZE + 20:
            out.append(("CHECK", f"coldest wall {res['Tw'].min():.1f} °C is within 20 °C of freezing "
                                 f"({salt.T_FREEZE} °C)"))
        # Check 3 - The solver gave a note about the flow
        # (for example, the operating point is past the end of the pump curve).
        if res["flow_note"]:
            out.append(("CHECK", res["flow_note"]))
    # Check 4 - The pump outlet is a minimum of 50 mm below the salt surface.
    sub = (loop.z_salt - loop.z0) * 1e3
    out.append(("OK" if sub >= 50 else "CHECK", f"pump outlet {sub:.0f} mm below the salt surface"
                + ("" if sub >= 50 else " (little submergence: measure the pump column)")))
    # Check 5 - The pressure stays above the cover-gas pressure (0 kPa g).
    # A negative gauge pressure can pull air into the loop through the joints.
    if pr is not None:
        if pr["min_P"] < 0:
            out.append(("CHECK", f"pressure drops to {pr['min_P']/1e3:+.2f} kPa g at '{pr['min_where']}' "
                                 f"(height {pr['min_z']:+.2f} m): joints there must be gas-tight"))
        else:
            out.append(("OK", "pressure stays above the cover gas everywhere"))
        # Check 6 - The closure error at the return outlet is less than 50 Pa ("full" return only).
        if np.isfinite(pr["closure"]) and abs(pr["closure"]) > 50:
            out.append(("CHECK", f"pressure does not close at the return outlet ({pr['closure']:+.0f} Pa)"))
    return out


# ---- 2.3  Build the document ----------------------------------------------------
def _steady_comparison_blocks(cmp):
    """Section 7: the blocks of compare_report (Cell 12), without its own title and date line.
    Its section headings become typed sub-headings, so the whole comparison stays in one section."""
    name, t0, t1 = cmp.get("window", ("", "", ""))
    out = [("h2", "7. Steady state: test vs 1-D model vs CFD"),
           ("text", f"Quasi-steady window: {name} ({t0} to {t1}). 1-D model = steady solution (Cell 6).")]
    for b in cmp["doc"]:
        if b[0] == "h1":
            continue
        if b[0] == "h2":
            out.append(("text", b[1].upper() + "\n" + "=" * len(b[1])))
        elif b[0] == "text" and b[1].startswith("Generated "):
            out.append(("text", "\n".join(b[1].splitlines()[1:])))      # keep the file and window lines
        else:
            out.append(b)
    return out


def _transient_blocks(tr):
    """Section 8: the transient run against the rig (Cells 13 inputs/run results).

    tr = {"rt": run result, "lt": LoopTransient, "meas": measured TCs, "pairs": {label: (model key, column)},
          "bc": inputs function, "t_start", "t_end", "t_split": "YYYY-MM-DD HH:MM", "t_freeze": °C, "hz": Hz}"""
    from solver_transient import plot_rig_comparison, compare_metrics, RTOL, MAX_STEP
    rt, lt, meas, pairs, bc = tr["rt"], tr["lt"], tr["meas"], tr["pairs"], tr.get("bc")
    t_start, t_end, t_split = tr["t_start"], tr["t_end"], tr["t_split"]
    doc = [("h2", "8. Transient: test vs 1-D transient model")]
    doc.append(("text", _kv([
        ("RUN", [
            ("Time window", f"{t_start} to {t_end[-5:]} ({rt['t'][-1] / 60:.0f} min), results every "
                            f"{rt['t'][1] - rt['t'][0]:.0f} s"),
            ("Start state", tr.get("start_note", "steady solution at the start conditions")),
            ("Inputs", tr.get("inputs_note", "tank T, sCO2 inlet T, sCO2 flow, sCO2 pressure")),
            ("Pump", f"{tr.get('hz', float('nan')):g} Hz; salt flow {rt['m_salt'].min():.3f} to "
                     f"{rt['m_salt'].max():.3f} kg/s (pump curve, quasi-steady)")]),
        ("SOLVER", [
            ("Method", "1-D finite volume (method of lines), implicit BDF (SciPy solve_ivp)"),
            ("Settings", f"rtol = {RTOL:g}, max step = {MAX_STEP:g} s"),
            ("Size", f"{lt.N} ODEs; {rt['nfev']} rhs calls; {rt['wall_time']:.0f} s")])])))
    doc += _figs(lambda: plot_rig_comparison(rt, meas, pairs, bc=bc,
                                             title=f"Transient model vs rig test, {t_start} to {t_end[-5:]}"))
    t_cut = (pd.Timestamp(t_split) - pd.Timestamp(t_start)).total_seconds()
    cut = lambda m, lo, hi: {k: (t[(t >= lo) & (t < hi)], T[(t >= lo) & (t < hi)]) for k, (t, T) in m.items()}
    cal = compare_metrics(rt, cut(meas, 0, t_cut), pairs)
    val = compare_metrics(rt, cut(meas, t_cut, 1e9), pairs)
    tab = pd.DataFrame({"sensor": cal["sensor"],
                        "RMSE cal [K]": cal["RMSE [K]"], "max cal [K]": cal["max |error| [K]"],
                        "mean cal [K]": cal["mean error [K]"],
                        "RMSE val [K]": val["RMSE [K]"], "max val [K]": val["max |error| [K]"],
                        "mean val [K]": val["mean error [K]"]})
    f2 = "{:.2f}"
    doc.append(("text", _table_text(f"ERRORS: model - measured (cal = to {t_split[-5:]}, val = from {t_split[-5:]})",
                                    tab, {c: f2 for c in tab.columns if c != "sensor"})))
    T_min_salt, T_min_surf = np.nanmin(rt["T_hx_min_salt"]), np.nanmin(rt["T_hx_min_surf"])   # NaN = HX empty
    k_min = int(np.nanargmin(rt["T_hx_min_surf"]))
    x_min = rt["x_hx"][np.nanargmin(rt["T_hx_surf"][:, k_min])]
    t_fr = tr.get("t_freeze", float("nan"))
    doc.append(("text", _kv([("FREEZE MARGIN (heat exchanger)", [
        ("Coldest salt", tC(T_min_salt, 1)),
        ("Coldest inner-tube surface (salt side)", f"{tC(T_min_surf, 1)} at {rt['t'][k_min] / 60:.0f} min, "
                                                   f"{x_min:.2f} m from the salt inlet"),
        ("Freezing point", tC(t_fr, 1)),
        ("Margin", f"{T_min_surf - t_fr:.1f} K")])])))
    return doc


def _build(loop, res, pr, hx, T, hz_list, flow_lpm, show_segments, title, comparison=None, transient=None):
    """Make the list of blocks for the full document, in document sequence.

    The arguments are the same as in full_report().
    Each section uses only the results that are available.
    Example: if pr is None, the document has no pressure section.
    """
    from steady_state_solver import tc_table, segment_table
    # Note: G here is the standard gravity, 9.80665 m/s². common.G is 9.81 m/s².
    # The difference is 0.03 %. It changes only the "m of salt" values in the text.
    LPM = common.LPM
    G = 9.80665
    salt = loop.salt
    # doc is the list of blocks. Start with the title and one line of general data.
    doc = [("h1", title)]
    head = f"Generated {datetime.datetime.now():%Y-%m-%d %H:%M}."
    if res is not None:
        op = f"{res['hz']:.1f} Hz" if res.get("hz") is not None else "fixed flow"
        head += f"  Operating point: {op}, tank {res['T_tank']:.1f} °C, room {res['T_amb']:.1f} °C."
    doc.append(("text", head))

    # ---------- shared numbers ----------
    # These values are used in more than one section.
    # If res is None (no solver result), most of these values are None or 0.
    m = res["m"] if res is not None else None
    rho_t = float(salt.rho(res["T_tank"] if res is not None else T))
    Q = m / rho_t if m is not None else None
    # Note: v is the velocity in the loop tube (loop.D). It is not the velocity in the HX annulus.
    v = Q / (np.pi * loop.D ** 2 / 4) if Q is not None else None
    mu_t = float(salt.mu(res["T_tank"] if res is not None else T))
    heater = float(sum(c["q_W"] for c in res["cells"] if c["q_W"] > 0)) if res is not None else 0.0
    hx_W = float(res["q_hx"].sum()) if res is not None else 0.0
    room_W = float(res["q_loss"].sum()) if res is not None else 0.0
    # tc = the predicted salt temperature at each thermocouple.
    # tcP = the pressure at each thermocouple (pressure.py). This is the pressure at the END of its segment.
    tc = tc_table(res) if res is not None else None
    tcP = pr["tcs"] if pr is not None and len(pr["tcs"]) else None
    # d = the data of the last HX calculation (hx.last). If there is no HX data, d is None.
    d = hx.last if (hx is not None and getattr(hx, "last", None)) else None

    # ---------- 1. summary ----------
    # Section 1 gives the most important results on one page.
    doc.append(("h2", "1. Summary"))
    g = []
    if res is not None:
        g.append(("OPERATING POINT", [
            ("VFD / pump speed", (f"{res['hz']:.1f} Hz / {res['N']:.0f} rpm" if res["hz"] is not None else "fixed flow")),
            ("Salt flow", f"{m:.3f} kg/s  =  {Q/LPM:.1f} L/min"),
            ("Velocity in the tube", f"{v:.2f} m/s"),
            ("Tank (pump inlet) temperature", tC(res['T_tank']) + ("  (set)" if res["fixed_tank"] else "  (solved)")),
            ("Room temperature", tC(res['T_amb'], 1))]))
        # One row for each thermocouple with its temperature.
        # If there is pressure data, a second row gives its pressure.
        rows = []
        for _, r in tc.iterrows():
            rows.append((f"{r['measurement point']}  (height {r['height [m]']:+.2f} m)", tC(r['predicted salt T [°C]'])))
            if tcP is not None:
                pp = tcP[tcP["measurement point"] == r["measurement point"]]
                if len(pp):
                    rows.append(("", pG(float(pp['P [kPa g]'].iloc[0]) * 1e3)))
        g.append(("THERMOCOUPLES (salt temperature, pressure)", rows))
        # Heat in = heat out. The balance error must be approximately 0 W.
        g.append(("HEAT BALANCE", [
            ("Tape heaters in", f"{heater:8.0f} W"),
            ("Heat exchanger out (to sCO2)", f"{hx_W:8.0f} W"),
            ("Lost to the room (pipes + HX shell)", f"{room_W:8.0f} W"),
            ("Tank must supply" if res["tank_net_W"] >= 0 else "Tank must reject", f"{abs(res['tank_net_W']):8.0f} W"),
            ("Balance error", f"{heater + res['tank_net_W'] - hx_W - room_W:+8.2f} W")]))
    # Add the HX group only if the HX model has results.
    if d is not None:
        g.append(("HEAT EXCHANGER", [
            ("Duty", f"{d['duty_W']:.0f} W   (effectiveness {d['eff']*100:.1f} %)"),
            ("Salt in -> out", tCC(d['T_salt_in'], d['T_salt_out'])),
            ("sCO2 in -> out", tCC(d['T_co2_in'], d['T_co2_out'])),
            ("sCO2 pressure in", pA(d['P_co2_in'])),
            ("sCO2 pressure out", pA(d['P_co2_out']))]))
    if pr is not None:
        g.append(("PRESSURE", [
            ("Pump outlet", pG(pr['P0'])),
            ("Pump pressure rise", dP(pr['dp_pump'])),
            ("Lowest", pG(pr['min_P'])),
            ("  where", f"'{pr['min_where']}', height {pr['min_z']:+.2f} m")]))
    # The checks come from _checks().
    g.append(("CHECKS", [(f"[{a}]", b) for a, b in _checks(loop, res, pr)]))
    doc.append(("text", _kv(g)))

    # ---------- 2. loop layout ----------
    # Section 2 describes the loop: tube, heights, tank and salt, and the drawing.
    doc.append(("h2", "2. Loop layout"))
    # Count the bends, unions and thermocouples. The class name gives the type of each part.
    n_b = sum(1 for p in loop.parts if type(p).__name__ == "Bend")
    n_u = sum(1 for p in loop.parts if type(p).__name__ == "Fitting")
    n_tc = sum(1 for p in loop.parts if type(p).__name__ == "Thermocouple")
    g = [("TUBE", [
        ("Tube", f"ID {loop.D*1e3:.1f} mm, wall {loop.wall_t*1e3:.2f} mm, SS316L"),
        ("Total length (bends included)", f"{loop.length:.3f} m"),
        ("Bends / unions / thermocouples", f"{n_b} / {n_u} / {n_tc}")])]
    # If one straight piece was sized to close the loop, show its length
    # and the length change from Cell 3.
    if loop.adjust_piece:
        L_adj = [p for p in loop.parts if type(p).__name__ == "Straight" and p.name == loop.adjust_piece][0].length
        g[0][1].append((f"'{loop.adjust_piece}' (sized to close the loop)",
                        f"{L_adj:.4f} m  ({loop.adjust_dL*1e3:+.1f} mm vs Cell 3)"))
    # Heights above the datum. The tank heights are included only if there is tank data.
    hrows = []
    t = loop.tank
    if t is not None:
        hrows += [("Top of the top plate", f"{t['z_lid']:+.3f} m"),
                  ("Top of the salt well", f"{t['z_top']:+.3f} m"),
                  ("Bottom of the dish", f"{t['z_bottom']:+.3f} m")]
    hrows += [("Highest point of the loop", f"{loop.z_max:+.3f} m"),
              ("Return outlet", f"{loop.z_return:+.3f} m  ({loop.return_type})"),
              ("Salt surface in the tank", f"{loop.z_salt:+.3f} m"),
              ("Pump outlet (impeller)", f"{loop.z0:+.3f} m")]
    g.append((f"HEIGHTS  (0 m = {loop.datum_label.lower()})", hrows))
    # Tank and salt data. If there is a measured salt level, compare it with the salt mass.
    if t is not None:
        trows = [("Salt well (ID x depth)", f"{t['D']*1e3:.1f} x {t['H']*1e3:.1f} mm  =  {t['V']*1e3:.2f} L"),
                 ("Salt in the system", f"{t['m']:.1f} kg  =  {t['V_salt']*1e3:.2f} L at {tC(t['T'], 0)}"),
                 ("Salt held in the loop", f"{t['m_loop']:.2f} kg  =  {t['V_loop']*1e3:.2f} L")]
        if t["meas"] is not None:
            trows += [("Measured level (running)", f"{t['meas']/INCH:.2f} in below the well top"),
                      ("Mass implied by the measured level", f"{t['m_implied']:.1f} kg"),
                      (f"Level {t['m']:.0f} kg would give", f"{(t['H']-t['level_mass'])/INCH:.2f} in below the well top")]
        g.append(("TANK AND SALT", trows))
    doc.append(("text", _kv(g)))
    # Add the loop drawing.
    doc += _figs(loop.draw)

    # ---------- 3. pump and flow ----------
    # Section 3 gives the pump operating point and the flow at each VFD frequency.
    doc.append(("h2", "3. Pump and flow"))
    rows = []
    if res is not None:
        rows += [("Operating point", (f"{res['hz']:.1f} Hz  ({res['N']:.0f} rpm)" if res["hz"] is not None
                                      else "fixed flow")),
                 ("Salt flow", f"{m:.3f} kg/s  =  {Q/LPM:.1f} L/min"),
                 ("Velocity / Reynolds (tube)", f"{v:.2f} m/s  /  {rho_t*v*loop.D/mu_t:,.0f}")]
    # Static lift: the height that the pump must lift the salt while the loop runs.
    # The minimum fill frequency lifts the salt to the highest point of the loop.
    rows += [("Static lift while running", f"{loop.static_head():.3f} m of salt = {dP(loop.static_head()*rho_t*G)}"),
             ("  (from the salt surface to the", f"{'return outlet' if loop.return_type == 'full' else 'highest point'})"),
             ("Minimum VFD to fill the loop", f"{loop.fill_hz():.1f} Hz  (lift to the highest point; add margin)")]
    g = [("OPERATING POINT", rows)]
    # Quick check at one flow and one salt temperature T (no heat transfer).
    # It gives the pressure drop and the VFD frequency for that flow.
    if flow_lpm is not None:
        Qc = flow_lpm * LPM
        rho, mu = float(salt.rho(T)), float(salt.mu(T))
        vc = Qc / (np.pi * loop.D ** 2 / 4)
        H = loop.system_head(Qc, T)
        try:
            hz_txt = f"{loop.hz_for_flow(Qc, T):.1f} Hz"
        except ValueError:
            hz_txt = f"above {loop.pump.max_hz:g} Hz"
        g.append((f"CHECK FLOW  ({tC(T, 0)}, single temperature)", [
            ("Flow", f"{flow_lpm:.1f} L/min  =  {Qc*rho:.3f} kg/s"),
            ("Velocity / Reynolds", f"{vc:.2f} m/s  /  {rho*vc*loop.D/mu:,.0f}"),
            ("Pressure drop", dP(H*rho*G)),
            ("  as salt head", f"{H:.3f} m of salt"),
            ("VFD needed", hz_txt)]))
    doc.append(("text", _kv(g)))
    # Table of the flow at each VFD frequency, at one salt temperature T.
    # If there is no flow, the note gives the reason.
    fr = []
    f_fill = loop.fill_hz()
    for hz in (hz_list or [20, 30, 40, loop.pump.rated_hz, loop.pump.max_hz]):
        q = loop.flow_at_hz(hz, T)
        fr.append({"VFD [Hz]": hz, "speed [rpm]": float(loop.pump.hz_to_rpm(hz)),
                   "flow [L/min]": q / LPM if q else np.nan,
                   "flow [kg/s]": q * float(salt.rho(T)) if q else np.nan,
                   "note": ("cannot fill the loop" if hz < f_fill else "") if q else loop.describe_flow(hz, T)})
    doc.append(("text", _table_text(f"FLOW vs VFD  ({tC(T, 0)}, single temperature)", pd.DataFrame(fr),
                                    {"VFD [Hz]": "{:.1f}", "speed [rpm]": "{:.0f}", "flow [L/min]": "{:.1f}",
                                     "flow [kg/s]": "{:.3f}"})))

    # ---------- 4. temperatures ----------
    if res is not None:
        # Section 4 gives the temperatures at the thermocouples, the range and the temperature plot.
        doc.append(("h2", "4. Temperatures"))
        # Rename the columns, add the temperature in K and add the pressure at each thermocouple.
        tt = tc.rename(columns={"predicted salt T [°C]": "salt T [°C]", "distance along loop [m]": "distance [m]"})
        tt.insert(tt.columns.get_loc("salt T [°C]") + 1, "salt T [K]", tt["salt T [°C]"] + 273.15)
        if tcP is not None:
            tt = tt.merge(tcP[["measurement point", "P [kPa g]"]], on="measurement point", how="left")
            tt["P [Pa g]"] = tt["P [kPa g]"] * 1e3
            tt["P [psig]"] = tt["P [kPa g]"] * 1e3 / PSI
        doc.append(("text", _table_text("AT THE THERMOCOUPLES", tt,
                                        {"distance [m]": "{:.2f}", "height [m]": "{:+.2f}",
                                         "salt T [°C]": "{:.2f}", "salt T [K]": "{:.2f}", "P [kPa g]": "{:+.2f}",
                                         "P [Pa g]": "{:+,.0f}", "P [psig]": "{:+.3f}"})))
        # The hottest and the coldest salt and wall temperatures.
        T_all = np.concatenate([[res["T_tank"]], res["T_out"]])
        doc.append(("text", _kv([("RANGE", [
            ("Salt, hottest", tC(T_all.max())),
            ("Salt, coldest", tC(T_all.min())),
            ("Tube wall, hottest", tC(res['Tw'].max(), 1)),
            ("Tube wall, coldest", tC(res['Tw'].min(), 1)),
            ("Room", tC(res['T_amb'], 1))])])))
        # Add the temperature plot.
        doc += _figs(lambda: plot_temperatures(res))

    # ---------- 5. heat exchanger ----------
    if d is not None:
        # Section 5 gives the HX data. It is included only if the HX model has results.
        doc.append(("h2", "5. Heat exchanger"))
        # geo = the coil geometry. It is None for a straight HX.
        # dp_parts = the parts of the sCO2 pressure drop, in this sequence:
        #     friction, acceleration, gravity, bends.
        geo = getattr(hx, "_geom", None)
        fr_, ac_, gr_, bd_ = d["dp_parts"]
        # Five groups: geometry, boundary conditions, results, heat transfer,
        # and values for the transient model (heat capacities and time constants).
        g = [("GEOMETRY", [
                ("Type", f"tube-in-tube, {hx.arrangement}-flow: salt in the annulus, sCO2 in the inner tube"),
                ("Inner tube (sCO2 inside)", f"{hx.inner_od_in:g}\" x {hx.inner_wall_in:g}\"  (ID {hx.D_ci*1e3:.2f} mm)"),
                ("Outer tube", f"{hx.outer_od_in:g}\" x {hx.outer_wall_in:g}\"  (ID {hx.D_si*1e3:.2f} mm)"),
                ("Annulus gap / hydraulic diameter", f"{hx.Dh_s/2*1e3:.2f} / {hx.Dh_s*1e3:.2f} mm"),
                ("Heated length", f"{d['L']:.3f} m"),
                ("Shape", (f"{geo['coils']} racetrack coils, R {geo['R']/INCH:.2f}\", {geo['bends']} x 180° bends"
                           if geo else "straight")),
                ("Segments", f"{d['n_seg']} x {d['L']/d['n_seg']*1e3:.2f} mm")]),
             ("BOUNDARY CONDITIONS", [
                ("Salt in", f"{tC(d['T_salt_in'])}, {d['m_salt']:.3f} kg/s  (from the loop)"),
                ("sCO2 in", f"{tC(d['T_co2_in'])}, {hx.mc:.4f} kg/s"),
                (f"sCO2 pressure ({hx.P_at}, set)", pA(hx.P_set)),
                ("Heat loss to the room", "yes (outer tube + insulation)" if hx.shell_loss else "no (adiabatic)")]),
             ("RESULTS", [
                ("Duty (heat to sCO2)", f"{d['duty_W']:.0f} W"),
                ("Salt in -> out", tCC(d['T_salt_in'], d['T_salt_out'])),
                ("Salt temperature drop", dT(d['T_salt_in'] - d['T_salt_out'])),
                ("sCO2 in -> out", tCC(d['T_co2_in'], d['T_co2_out'])),
                ("sCO2 temperature rise", dT(d['T_co2_out'] - d['T_co2_in'])),
                ("Effectiveness", f"{d['eff']*100:.1f} %"),
                ("LMTD", dT(d['LMTD'], 1)),
                ("UA", f"{d['UA']:.2f} W/K"),
                ("Heat lost through the shell", f"{d['loss_W']:.1f} W" if hx.shell_loss else "0 W (adiabatic)"),
                ("sCO2 pressure in", pA(d['P_co2_in'])),
                ("sCO2 pressure out", pA(d['P_co2_out'])),
                ("sCO2 pressure drop", dP(d['dp_co2'])),
                ("  friction / bends / acceleration / gravity",
                 f"{fr_/1e3:.2f} / {bd_/1e3:.2f} / {ac_/1e3:.2f} / {gr_/1e3:.2f} kPa"),
                ("Salt friction drop (annulus only)", dP(d['dp_salt']))]),
             ("HEAT TRANSFER", [
                ("Salt: velocity / Re / h", f"{d['v_salt']:.2f} m/s / {d['Re_salt']:,.0f} / {d['h_salt']:.0f} W/m²-K"),
                ("sCO2: velocity / Re / h", f"{d['v_co2']:.2f} m/s / {d['Re_co2']:,.0f} / {d['h_co2']:.0f} W/m²-K"),
                ("Coil correction", (f"on {hx._fc*100:.0f} % of the length ({hx.coil_extent}); sCO2 "
                                     f"{'on' if hx._coil else 'off'}, salt {'on' if hx.salt_coil_correction else 'off'}, "
                                     f"sCO2 friction {'coil' if hx.coil_friction else 'straight'}") if geo else "none")]),
             ("FOR THE TRANSIENT MODEL", [
                ("Heat capacity: salt / wall / sCO2", f"{d['C_salt']/1e3:.2f} / {d['C_wall']/1e3:.2f} / {d['C_co2']/1e3:.3f} kJ/K"),
                ("Transit time: salt / sCO2", f"{d['t_salt']:.2f} / {d['t_co2']:.2f} s"),
                ("Wall response time (per segment)", f"{d['tau_wall']:.2f} s")])]
        doc.append(("text", _kv(g)))
        # Add the HX plot.
        doc += _figs(hx.plot)

    # ---------- 6. pressure ----------
    if pr is not None:
        # Section 6 gives the pressure budget, the pressure levels and the pressure plot.
        doc.append(("h2", "6. Pressure"))
        # Pressure budget: the pump pressure rise is equal to the sum of the terms below it.
        # The buoyancy term has a minus sign. A positive buoyancy value decreases the pressure that the pump must give.
        rows = [("Pump pressure rise", dP(pr['dp_pump'])),
                ("  = tube friction", dP(pr['fric'])),
                ("  + bends, unions, TCs", dP(pr['minor'])),
                ("  + exit into the tank", dP(pr['exit'])),
                ("  + static lift", dP(pr['static']) + f"  ({pr['static']/(rho_t*G):.3f} m of salt)"),
                ("  - buoyancy (hot vs cold salt)", dP(-pr['buoy']))]
        if not np.isnan(pr["dp_pump_curve"]):
            rows.append(("Pump curve at this flow", dP(pr['dp_pump_curve'])))
        g = [("PRESSURE BUDGET", rows),
             ("LEVELS  (gauge = above the cover gas, " + f"{pA(pr['P_cover_kPa']*1e3)})", [
                 ("Pump outlet (highest)", pG(pr['P0'])),
                 ("Lowest", pG(pr['min_P'])),
                 ("  where", f"'{pr['min_where']}', height {pr['min_z']:+.2f} m"),
                 ("Return outlet check", f"{pr['closure']:+8.2f} Pa  (should be ~0)" if np.isfinite(pr["closure"])
                                         else "n/a (free_fall)")])]
        doc.append(("text", _kv(g)))
        # Add the pressure plot.
        doc += _figs(lambda: plot_pressure(pr))

    # ---------- 7. steady comparison (Cell 12) ----------
    if comparison is not None and comparison.get("doc"):
        doc += _steady_comparison_blocks(comparison)

    # ---------- 8. transient (transient cells) ----------
    if transient is not None:
        doc += _transient_blocks(transient)

    # ---------- appendix ----------
    if show_segments and res is not None:
        # Appendix A - one row for each segment: outlet temperature, maximum wall temperature,
        # heat in or out, and heat loss to the room. All values are at the END of each segment.
        doc.append(("h2", "Appendix A. Temperatures by segment"))
        st = segment_table(res)
        # Heat in(+)/out(-) = heater power - HX heat. A value of 0 shows as an empty cell.
        heat = (st["heater [W]"].fillna(0) - st["HX removed [W]"].fillna(0)).replace(0, np.nan)
        A1 = pd.DataFrame({"#": st["#"], "segment": st["segment"], "length [m]": st["length [m]"],
                           "height end [m]": st["height end [m]"],
                           "T out [°C]": st["T out [°C]"], "T out [K]": st["T out [°C]"] + 273.15,
                           "max wall [°C]": st["max wall [°C]"], "max wall [K]": st["max wall [°C]"] + 273.15,
                           "heat in(+)/out(-) [W]": heat, "loss to room [W]": st["loss to room [W]"]})
        doc.append(("text", _table_text("Temperatures and heat, at the END of each segment", A1,
                                        {"length [m]": "{:.3f}", "height end [m]": "{:+.3f}", "T out [°C]": "{:.2f}",
                                         "T out [K]": "{:.2f}", "max wall [°C]": "{:.1f}", "max wall [K]": "{:.1f}",
                                         "heat in(+)/out(-) [W]": "{:+.0f}", "loss to room [W]": "{:.1f}"})))
        # Appendix B - one row for each segment: pressure change from the flow, in three units.
        dpk = st["ΔP flow [kPa]"]
        A2 = pd.DataFrame({"#": st["#"], "segment": st["segment"], "ΔP flow [kPa]": dpk, "ΔP flow [Pa]": dpk * 1e3,
                           "ΔP flow [psi]": dpk * 1e3 / PSI})
        fmt2 = {"ΔP flow [kPa]": "{:.3f}", "ΔP flow [Pa]": "{:,.0f}", "ΔP flow [psi]": "{:.4f}"}
        # Add the pressure at the end of each segment from pressure.py.
        # Note: the rows of the two tables are joined by position.
        # The two tables must have the same segments in the same sequence.
        if pr is not None:
            Pk = pr["table"]["P end [kPa g]"].values
            A2["P end [kPa g]"], A2["P end [Pa g]"], A2["P end [psig]"] = Pk, Pk * 1e3, Pk * 1e3 / PSI
            fmt2.update({"P end [kPa g]": "{:+.2f}", "P end [Pa g]": "{:+,.0f}", "P end [psig]": "{:+.3f}"})
        doc.append(("h2", "Appendix B. Pressure by segment"))
        doc.append(("text", _table_text("Pressure, at the END of each segment", A2, fmt2)))

    # Join text blocks that are next to each other into one block.
    # This gives fewer and longer typed blocks.
    # merge neighbouring text blocks into one typed block
    out = []
    for b in doc:
        if b[0] == "text" and out and out[-1][0] == "text":
            out[-1] = ("text", out[-1][1] + "\n\n" + b[1])
        else:
            out.append(b)
    return out


# =====================================================================
#  PART 3 - SHOW THE DOCUMENT IN THE NOTEBOOK (WHITE PAGE, TYPEWRITER TEXT)
# =====================================================================
# _PAGE = the style of the page: white background, grey frame, maximum width 1100 px.
# _PRE = the style of the typed text: typewriter font, 12 px, no line wrap.
_PAGE = ("background:#ffffff;color:#111111;padding:18px 26px;max-width:1100px;"
         "border:1px solid #d0d0d0;font-family:'DejaVu Sans',Arial,sans-serif;")
_PRE = ("font-family:'DejaVu Sans Mono',Consolas,'Courier New',monospace;font-size:12px;line-height:1.35;"
        "white-space:pre;overflow-x:auto;margin:6px 0 10px 0;color:#111111;background:#ffffff;")


def _show_notebook(doc):
    """Show the document in the notebook as one HTML page.

    If the code does not run in IPython, the function prints the headings and the text.
    The printed output has no figures.
    """
    from html import escape
    import base64
    parts = []
    # Change each block into HTML.
    for b in doc:
        if b[0] == "h1":
            parts.append(f"<div style='font-size:22px;font-weight:bold;margin:4px 0 6px 0'>{escape(b[1])}</div>")
        elif b[0] == "h2":
            parts.append(f"<div style='font-size:17px;font-weight:bold;margin:18px 0 4px 0;"
                         f"border-bottom:1px solid #999'>{escape(b[1])}</div>")
        elif b[0] == "text":
            parts.append(f"<pre style=\"{_PRE}\">{escape(b[1])}</pre>")
        elif b[0] == "img":
            # Put the PNG image directly in the HTML as base64 text.
            parts.append(f"<img style='max-width:100%;margin:6px 0' "
                         f"src='data:image/png;base64,{base64.b64encode(b[1]).decode()}'/>")
    html = f"<div style=\"{_PAGE}\">" + "".join(parts) + "</div>"
    # In IPython, show the HTML page.
    # Note: this test is True also in an IPython terminal. There, the HTML does not show correctly.
    # common._in_notebook() is a more exact test.
    try:
        from IPython import get_ipython
        from IPython.display import display, HTML
        if get_ipython() is not None:
            display(HTML(html))
            return
    except Exception:
        pass
    for b in doc:                                     # plain console fallback
        if b[0] in ("h1", "h2"):
            print("\n" + b[1] + "\n" + "=" * len(b[1]))
        elif b[0] == "text":
            print(b[1])


# =====================================================================
#  PART 4 - PDF
# =====================================================================
def _save_pdf(doc, path, title):
    """Save the document as a PDF file (US letter, 0.5 in margins).

    Each section after the first starts on a new page.
    A heading stays on the same page as the start of its section.
    This function needs the reportlab and PIL (Pillow) packages.
    The result is the full path of the PDF file.
    """
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.lib.units import inch
        from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Preformatted, Image, HRFlowable,
                                        KeepTogether, PageBreak)
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        from reportlab.lib import colors
    except ImportError:
        raise ImportError("reportlab is not installed: run  %pip install reportlab  then restart the kernel")
    import matplotlib
    from xml.sax.saxutils import escape
    from PIL import Image as PILImage

    # Fonts: DejaVu (text), DejaVu-Bold (headings) and DejaVuMono (typed text).
    # These fonts can show Greek letters and the ° symbol. Matplotlib includes them.
    fdir = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
    for name, f in (("DejaVu", "DejaVuSans.ttf"), ("DejaVu-Bold", "DejaVuSans-Bold.ttf"),
                    ("DejaVuMono", "DejaVuSansMono.ttf")):
        pdfmetrics.registerFont(TTFont(name, os.path.join(fdir, f)))

    # Page: US letter, 0.5 in margins. width = the width of the text area.
    page_w = letter[0]
    margin = 0.5 * inch
    width = page_w - 2 * margin
    # Text styles: H1 = document title, H2 = section heading.
    H1 = ParagraphStyle("H1", fontName="DejaVu-Bold", fontSize=17, leading=22, spaceAfter=4)
    H2 = ParagraphStyle("H2", fontName="DejaVu-Bold", fontSize=13, leading=17, spaceBefore=12, spaceAfter=2)

    MONO = 7.2                                   # one font size for all typed text (pt)
    mono = ParagraphStyle("M", fontName="DejaVuMono", fontSize=MONO, leading=MONO * 1.32)
    # The number of characters on one line. A DejaVu Mono character is 0.602 × the font size wide.
    max_chars = int(width / (0.602 * MONO))      # characters that fit across the page
    import textwrap
    # n_h2 counts the section headings.
    # story is the list of items in the PDF. pending keeps a heading until its first block comes.
    n_h2 = 0
    story, pending = [], []                      # pending: heading waiting to be kept with its first block

    # Add items to the story.
    # If a heading is in pending, keep the heading and these items on the same page.
    def add(*flowables):
        nonlocal pending
        if pending:
            story.append(KeepTogether(pending + list(flowables)))
            pending = []
        else:
            story.extend(flowables)

    # Change each block into PDF items.
    for b in doc:
        if b[0] == "h1":
            add(Paragraph(escape(b[1]), H1))
        elif b[0] == "h2":
            n_h2 += 1
            if n_h2 > 1:
                story.append(PageBreak())            # every section after the first starts a new page
            pending = [Paragraph(escape(b[1]), H2),
                       HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#888888"), spaceAfter=4)]
        elif b[0] == "text":
            # Wrap the lines that are too long for the page. The continuation lines start with 4 spaces.
            txt = "\n".join(textwrap.fill(line, max_chars, subsequent_indent="    ") if len(line) > max_chars
                            else line for line in b[1].splitlines())
            b = ("text", txt)
            # A long block (more than 40 lines) can go across pages.
            # Keep only its first 30 lines on the same page as the heading.
            if pending and b[1].count("\n") > 40:            # long block: keep heading with its first lines
                first, rest = b[1].split("\n", 30)[:30], b[1].split("\n", 30)[30]
                add(Preformatted("\n".join(first), mono))
                story += [Preformatted(rest, mono), Spacer(1, 4)]
            else:
                add(Preformatted(b[1], mono), Spacer(1, 4))
        elif b[0] == "img":
            # Scale the image. The image was made at 150 dpi, and the PDF uses 72 points per inch.
            # The image must not be wider than the text area or higher than 5.2 in.
            im = PILImage.open(io.BytesIO(b[1]))
            w_px, h_px = im.size
            w = min(width, w_px * 72 / 150)
            h = w * h_px / w_px
            h_max = 5.2 * inch                               # leaves room for the section's tables
            if h > h_max:
                h = h_max
                w = h * w_px / h_px
            add(Image(io.BytesIO(b[1]), width=w, height=h), Spacer(1, 6))

    # If the last block is a heading, add it.
    if pending:
        story.extend(pending)

    # Make the PDF file.
    SimpleDocTemplate(path, pagesize=letter, leftMargin=margin, rightMargin=margin,
                      topMargin=margin, bottomMargin=margin, title=title).build(
        story)
    return os.path.abspath(path)


# =====================================================================
#  PART 5 - PUBLIC FUNCTION
# =====================================================================
def full_report(loop, res=None, pr=None, hx=None, T=300.0, hz_list=None, flow_lpm=None,
                show_segments=True, pdf=None, title="UCF Molten Salt Loop — Model Results",
                comparison=None, transient=None):
    """Show all the results as one typed document. If you give a PDF file name, also save a PDF.

    Arguments:
        loop           The LoopLayout (Cell 5).
        res            The result of solve_steady (Cell 6). None = no solver sections.
        pr             The result of pressure_along_loop (Cell 7). None = no pressure section.
        hx             The HX model (Cell 4). It gives the HX section and the HX plot.
        T              The salt temperature [°C] for the quick checks at one temperature.
        hz_list        The VFD frequencies [Hz] for the table "FLOW vs VFD".
        flow_lpm       The flow [L/min] for the quick check "CHECK FLOW". None = no check.
        show_segments  True = include the long tables for each segment (Appendix A and B).
        pdf            The PDF file name, for example "MS_Loop_report.pdf". None = no PDF.
        title          The title of the document.
        comparison     The result of compare_report (Cell 12): section 7. None = no section 7.
        transient      Dict with the transient run (see _transient_blocks): section 8. None = no section 8.
    """
    # 1. Make the document. 2. Show it in the notebook. 3. If pdf is given, save the PDF.
    doc = _build(loop, res, pr, hx, T, hz_list, flow_lpm, show_segments, title, comparison, transient)
    _show_notebook(doc)
    if pdf:
        print(f"Saved: {_save_pdf(doc, pdf, title)}")