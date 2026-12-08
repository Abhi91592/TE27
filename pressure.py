"""
pressure.py
===========
This file calculates the salt pressure along the loop.
It uses the temperatures from solve_steady (steady_state_solver.py, Cell 6).
It does not calculate new pressure losses. It uses the losses from the solver result.

Procedure:
    The calculation starts at the pump outlet.
    It moves cell by cell in the flow direction:
        P_next = P - (friction) - (bends, fittings and TCs) - rho_local * g * dz
    Each cell uses its own salt density, from its solved temperature.
    Thus, hot salt in the riser is lighter than cool salt in other parts of the loop.

Pressure units:
    Gauge pressure [kPa g] is relative to the tank cover gas.
    Absolute pressure [kPa a] = gauge pressure + cover-gas pressure.
    You give the cover-gas pressure. The default is atmospheric pressure.

Heights:
    All heights are above the loop datum (loop.datum_label).
    The return outlet is at loop.z_return.
    The tank salt surface is at loop.z_salt, below the return outlet.

Pump outlet pressure:
    P0 = (salt depth above the pump outlet) + (pump pressure rise) - (velocity head)
    The velocity head is the pressure that the pump uses to move the salt from rest in the tank.

Return types:
    "full"       The return tube is full of salt.
                 The salt goes out of the return outlet as a free jet into the cover gas.
                 Thus, the pressure at the return outlet must be the cover-gas pressure (0 kPa g).
                 The difference from 0 kPa g is the closure check.
    "free_fall"  After the highest point, the down leg is not full of salt.
                 Thus, the pressure in the down leg is the cover-gas pressure (0 kPa g).
                 There is no closure check.

Use in the notebook (Cell 7):
    pr = pressure_along_loop(res, P_cover_kPa=P_COVER_KPA)
The report (report.py, Cell 8) shows the results.

Contents:
    Part 1  Calculation    pressure_along_loop(res, P_cover_kPa)
    Part 2  Results        plot_pressure(pr, save)
"""

import numpy as np
import pandas as pd

from common import G, LPM, engineering_plot, style_axes, style_legend, mark_hx, INK


# =====================================================================
#  PART 1 - CALCULATION
# =====================================================================

def pressure_along_loop(res, P_cover_kPa=101.325):
    """Calculate the pressure at the end of each cell and each segment.

    Arguments:
        res          The result of solve_steady (Cell 6).
        P_cover_kPa  The absolute pressure of the tank cover gas [kPa].
                     Use 101.325 kPa if the tank is open to the atmosphere.

    The result is a dictionary. The most important items are:
        "table"      A DataFrame with one row for each segment.
        "tcs"        A DataFrame with the pressure at each measurement point.
        "P_cells"    The gauge pressure at the end of each cell [Pa g].
        "min_P"      The lowest pressure in the loop [Pa g], and
                     "min_where", "min_z" give its location.
        "max_P"      The highest pressure in the loop [Pa g].
        "closure"    The closure error at the return outlet [Pa] ("full" return only).
    All pressures in the dictionary are in Pa. The tables are in kPa.
    """

    # ---- 1.1  Make sure that the solver has a solution -----------------------
    # If solve_steady did not find a solution, stop with an error message.
    if not res.get("ok"):
        raise ValueError("solve_steady has no solution: " + str(res.get("message")))

    # ---- 1.2  Get the data from the solver result -----------------------------
    loop, cells, salt = res["loop"], res["cells"], res["loop"].salt
    m, T_t = res["m"], res["T_tank"]          # Mass flow [kg/s] and tank temperature [°C].
    rho_t = float(salt.rho(T_t))              # Salt density in the tank [kg/m³].
    T = res["T_mid"]                          # Salt temperature at the middle of each cell [°C].
    rho = salt.rho(T)                         # Salt density in each cell [kg/m³].
    dz = np.array([c["dz"] for c in cells])   # Height change of each cell [m]. Up is positive.
    A = np.array([c["A"] for c in cells])     # Flow area of each cell [m²]. In the HX, this is the annulus.
    v = m / (rho * A)                         # Salt velocity in each cell [m/s].

    # ---- 1.3  Pressure rise of the pump -----------------------------------------
    # fr = friction loss of each cell [Pa].
    # mn = minor loss of each cell (bends, fittings and TCs) [Pa].
    fr, mn = res["dp_fric"], res["dp_minor"]

    # The loop needs this total pressure rise from the pump:
    #     friction + minor losses + exit loss + buoyancy term + static head.
    dp_need = fr.sum() + mn.sum() + res["dp_exit"] + res["dp_buoy"] + res["dp_static"]

    # At the solved operating point, the pump gives the pressure rise that the loop needs.
    dp_pump = dp_need

    # For comparison, calculate the pressure rise from the pump curve at the solved flow and speed.
    # If the result has no pump speed, this value is NaN.
    if res.get("N") is not None:
        dp_pump_curve = rho_t * G * float(loop.pump.head(m / rho_t, res["N"]))
    else:
        dp_pump_curve = np.nan

    # ---- 1.4  Pressure at the pump outlet ----------------------------------------
    # The salt above the pump outlet gives a pressure: rho · g · depth.
    P_in_pump = rho_t * G * (loop.z_salt - loop.z0)

    # The velocity at the pump outlet (first cell), with the tank density.
    v0 = m / (rho_t * A[0])

    # Static pressure at the pump outlet [Pa g].
    # The pump uses part of its pressure rise to move the salt from rest.
    # Thus, subtract the velocity head (rho · v² / 2).
    P0 = P_in_pump + dp_pump - 0.5 * rho_t * v0 ** 2

    # ---- 1.5  Pressure at the end of each cell -----------------------------------
    # Height term of each cell. Each cell uses its own density.
    # If the salt goes up, the pressure decreases. If the salt goes down, the pressure increases.
    dp_elev = rho * G * dz

    # Subtract the losses and the height term, cell after cell.
    # np.cumsum gives the total from the first cell to each cell.
    P_end = P0 - np.cumsum(fr + mn + dp_elev)

    # ---- 1.6  Closure check at the return outlet ("full" return) ----------------
    # The salt goes out of the return outlet as a free jet into the cover gas (0 Pa g).
    # The expected value also includes the small change of the velocity head
    # between the pump outlet and the return outlet.
    # If the closure is not approximately 0 Pa, the solver and this file do not agree.
    # Then, examine the heights and the losses.
    P_expect = res["dp_exit"] - 0.5 * rho_t * v0 ** 2
    closure = P_end[-1] - P_expect

    # ---- 1.7  "free_fall" return: down leg open to the cover gas ----------------
    # After the highest cell, the down leg is not full of salt.
    # Set the pressure in these cells to the cover-gas pressure (0 Pa g).
    # A closure check is not possible. Set it to NaN.
    partly_full = np.zeros(len(cells), bool)
    if loop.return_type == "free_fall":
        z_cells = np.array([c["z_end"] for c in cells])
        i_top = int(np.argmax(z_cells))          # The index of the highest cell.
        partly_full[i_top + 1:] = True            # All the cells after the highest cell.
        P_end = np.where(partly_full, 0.0, P_end)
        closure = np.nan

    # ---- 1.8  Table: one row for each segment -----------------------------------
    # A segment (for example, a riser or the HX) contains many cells.
    # seg gives the segment number of each cell.
    seg = np.array([c["seg"] for c in cells])
    rows = []
    for j, s in enumerate(loop.segments):
        idx = np.where(seg == j)[0]              # The cells of this segment.
        rows.append({
            "#": j + 1,
            "segment": s.name,
            "height end [m]": cells[idx[-1]]["z_end"],                  # Height at the end of the segment.
            "salt T [°C]": float(np.mean(T[idx])),                       # Mean salt temperature.
            "flow [L/min]": float(m / np.mean(rho[idx]) / LPM),          # Volume flow at the mean density.
            "velocity [m/s]": float(np.mean(v[idx])),                    # Mean velocity.
            "friction [kPa]": float(fr[idx].sum()) / 1e3,                # Total friction loss.
            "bends + fittings [kPa]": float(mn[idx].sum()) / 1e3,        # Total minor loss.
            # Pressure change from height. A value below 0.5 Pa shows as 0 (horizontal segment).
            # The sign is positive if the pressure increases (salt goes down).
            "height change [kPa]": -float(dp_elev[idx].sum()) / 1e3 if abs(dp_elev[idx].sum()) > 0.5 else 0.0,
            "P end [kPa g]": float(P_end[idx[-1]]) / 1e3,                # Pressure at the end of the segment.
        })
    table = pd.DataFrame(rows)

    # ---- 1.9  Pressure at the measurement points (thermocouples) ----------------
    # Each point gives the number of its segment.
    # If the segment number is less than 0, the point is at the pump outlet. Use P0.
    # Otherwise, use the pressure at the END of the segment.
    # Note: this is the segment end, not the exact position of the point.
    # plot_pressure() interpolates at the exact position. Thus, the two values can be different.
    tcs = []
    for p in loop.points:
        j = p["segment"]
        P = P0 if j < 0 else float(P_end[np.where(seg == j)[0][-1]])
        tcs.append({"measurement point": p["name"],
                    "height [m]": p["z m"],
                    "P [kPa g]": P / 1e3,
                    "P [kPa a]": P / 1e3 + P_cover_kPa})     # Absolute = gauge + cover gas.

    # ---- 1.10  Results ------------------------------------------------------------
    # Find the cell with the lowest pressure.
    # A low pressure can cause gas to come out of the salt or air to come into the loop.
    i_min = int(np.argmin(P_end))

    return {
        # Input and tables
        "res": res, "table": table, "tcs": pd.DataFrame(tcs), "P_cover_kPa": P_cover_kPa,
        # Pump
        "P0": P0, "P_in_pump": P_in_pump, "dp_pump": dp_pump, "dp_pump_curve": dp_pump_curve,
        # Pressure, position and height at the end of each cell
        "P_cells": P_end,
        "x_cells": np.array([c["x_end"] for c in cells]),
        "z_cells": np.array([c["z_end"] for c in cells]),
        # Lowest and highest pressure
        "min_P": float(P_end[i_min]), "min_where": cells[i_min]["name"],
        "min_z": cells[i_min]["z_end"], "max_P": float(max(P0, P_end.max())),
        # Total of each pressure term [Pa]
        "fric": float(fr.sum()), "minor": float(mn.sum()), "exit": float(res["dp_exit"]),
        "buoy": float(res["dp_buoy"]), "static": float(res["dp_static"]),
        # Other values
        "rho_t": rho_t, "closure": closure, "m": m,
    }


# =====================================================================
#  PART 2 - RESULTS
# =====================================================================

@engineering_plot
def plot_pressure(pr, save=None):
    """Plot the pressure (top) and the tube height (bottom) along the loop.

    Arguments:
        pr     The result of pressure_along_loop().
        save   A file name (for example, "pressure.png"). If you give it,
               the function also saves the figure in that file.
    The plot has the same style as the loop drawing.
    """
    import matplotlib.pyplot as plt

    # ---- 2.1  Data for the plot ---------------------------------------------------
    # Add the pump outlet (x = 0) as the first point.
    res = pr["res"]
    cells = res["cells"]
    x = np.concatenate([[0.0], pr["x_cells"]])                     # Distance along the loop [m].
    P = np.concatenate([[pr["P0"]], pr["P_cells"]]) / 1e3          # Pressure [kPa g].
    z = np.concatenate([[res["loop"].z0], pr["z_cells"]])          # Height [m].

    # ---- 2.2  Figure with two plots -------------------------------------------------
    # The top plot (pressure) is larger than the bottom plot (height).
    # The two plots use the same x axis.
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 2]})

    # Show the start and the end of the HX on the two plots.
    # Write the "HX" label only on the top plot.
    mark_hx(ax1, cells)
    mark_hx(ax2, cells, label=False)

    # ---- 2.3  Top plot: pressure ------------------------------------------------------
    # Pressure line.
    ax1.plot(x, P, color="#1f6f3f", lw=3.2, label="pressure")

    # Dotted line at the cover-gas pressure (0 kPa g).
    ax1.axhline(0, color=INK, lw=1.2, ls=":")
    ax1.annotate("cover gas (0 kPa g)", (x[0], 0), xytext=(4, 3), textcoords="offset points",
                 va="bottom", ha="left", fontsize=11, fontweight="bold")

    # Red triangle and label at the lowest pressure.
    i = int(np.argmin(P))
    ax1.plot(x[i], P[i], "v", color="#b22222", ms=11, zorder=6)
    ax1.annotate(f"LOWEST {P[i]:+.1f} kPa g", (x[i], P[i]), xytext=(14, -6), textcoords="offset points",
                 ha="left", va="top", fontsize=11, fontweight="bold", color="#b22222")

    # Add 15 % of the pressure range above and below the line. This gives space for the labels.
    span = P.max() - P.min()
    ax1.set_ylim(P.min() - 0.15 * span, P.max() + 0.15 * span)

    # A white circle and a label at each measurement point.
    # The pressure at the point comes from linear interpolation at its exact position.
    loop = res["loop"]
    for p in loop.points:
        xi = p["x m"]
        Pi = np.interp(xi, x, P)
        ax1.plot(xi, Pi, "o", ms=9, mfc="white", mec=INK, mew=1.6, zorder=5)
        ax1.annotate(f"{p['name']}\n{Pi:+.1f}", (xi, Pi), xytext=(0, 11), textcoords="offset points",
                     ha="center", fontsize=11, fontweight="bold", color=INK)

    # Grid, axis label and title.
    style_axes(ax1, None, "pressure [kPa g]")
    ax1.set_title(f"PRESSURE ALONG THE LOOP ({pr['m']:.3f} kg/s, TANK {res['T_tank']:.1f} °C)")

    # Legend. The symbols are made here because the plot has many separate lines and circles.
    from matplotlib.lines import Line2D
    style_legend(ax1, [Line2D([], [], color="#1f6f3f", lw=3.2),
                       Line2D([], [], marker="o", ls="", ms=9, mfc="white", mec=INK, mew=1.6),
                       Line2D([], [], color="#1f4e9a", lw=1.4, ls="--")],
                 ["pressure", "thermocouple", "heat exchanger (HX) ends"], loc="upper right")

    # ---- 2.4  Bottom plot: tube height ---------------------------------------------------
    # Height line of the tube.
    ax2.plot(x, z, color=INK, lw=3.2)

    # Grey dotted line at the height of the return outlet.
    z_ret = res["loop"].z_return
    ax2.axhline(z_ret, color="0.35", lw=1.0, ls=":")
    ax2.annotate(f"return outlet ({z_ret:+.2f} m)", (0.8 * x[-1], z_ret), xytext=(-4, 4),
                 textcoords="offset points", va="bottom", ha="right", fontsize=11,
                 fontweight="bold", color="0.3")

    # Orange dashed line at the height of the tank salt surface.
    zs = res["loop"].z_salt
    ax2.axhline(zs, color="#e0a030", lw=1.4, ls="--")
    ax2.annotate("tank salt surface", (0.8 * x[-1], zs), xytext=(-4, -4), textcoords="offset points",
                 va="top", ha="right", fontsize=11, fontweight="bold", color="#b07010")

    # Grid, axis labels and height range.
    # The range includes the tube, the salt surface and the datum (0 m).
    style_axes(ax2, "distance along the loop [m]", "height [m]")
    ax2.set_ylim(min(z.min(), zs, 0.0) - 0.35, z.max() + 0.2)

    # ---- 2.5  Show and save the figure ----------------------------------------------------
    fig.tight_layout()
    fig.canvas.draw()
    if save:
        fig.savefig(save, dpi=150)
    plt.show()