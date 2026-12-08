"""
common.py
=========
This file contains shared constants and display helpers.
All other files import from this file.
Thus, each item has only one definition.

Contents:
    Part 1  Units           G, INCH, FT, GPM, LPM, HP
    Part 2  Time input      value_at(x, t)
    Part 3  Tables          show(df, title, formats), show_rows(rows, title)
    Part 4  Plot style      ENGINEERING_RC, engineering_plot, style_axes,
                            style_legend, mark_hx
"""

import pandas as pd


# =====================================================================
#  PART 1 - UNITS
# =====================================================================
# The model uses SI units for all calculations.
# Use these constants only to change datasheet values into SI units.

G = 9.81               # Gravity acceleration, in m/s².
INCH = 0.0254          # Length of 1 inch, in m.
FT = 0.3048            # Length of 1 foot, in m.
GPM = 6.30902e-5       # Flow of 1 US gallon per minute, in m³/s.
LPM = 1.0 / 60000.0    # Flow of 1 litre per minute, in m³/s.
HP = 745.7             # Power of 1 horsepower, in W.


# =====================================================================
#  PART 2 - TIME INPUT
# =====================================================================
# An input value can be a constant number or a function of time.
# A steady-state run uses a constant number.
# A transient run uses a function of time (for example, a heater step).
# This function gives the correct value for the two types.

def value_at(x, t=0.0):
    """Get the value of input x at time t.
    If x is a function, this function calculates x(t).
    If x is a number, this function gives x.
    The result is always a float.
    """
    if callable(x):
        return float(x(t))
    return float(x)


# =====================================================================
#  PART 3 - TABLES
# =====================================================================
# ---- 3.1  Find if the code runs in a Jupyter notebook ----------------
# A Jupyter notebook can display HTML tables.
# A script or a terminal can display only plain text.
# show() uses this function to select the correct type of table.

def _in_notebook():
    """Find if the code runs in a Jupyter notebook.
    The result is True only in a Jupyter notebook.
    The result is False in a script or in an IPython terminal.
    If IPython is not installed, the result is False.
    """
    try:
        from IPython import get_ipython
        shell = get_ipython()
        # A Jupyter notebook kernel has "IPKernelApp" in its configuration.
        return shell is not None and "IPKernelApp" in shell.config
    except Exception:
        return False


# ---- 3.2  Capture mode ------------------------------------------------
# Usually, _CAPTURE is None. Then show() displays each table.
# The report module (report.capture) can set _CAPTURE to a list.
# Then show() adds each table to that list and does not display it.
# The report uses that list to make a document with all the tables.

_CAPTURE = None


# ---- 3.3  Display a table ----------------------------------------------

def show(df, title="", formats=None, align="right"):
    """Display a pandas DataFrame as a table.

    Arguments:
        df       The data to display.
        title    The text above the table.
        formats  The number format for each column.
                 Example: {"T [°C]": "{:.1f}"}.
        align    The text alignment in the cells.
                 Use "right" for numbers. Use "left" for text.

    The function does one of these three procedures, in this sequence:
        1. In capture mode, it keeps the table in _CAPTURE.
        2. In a Jupyter notebook, it displays a styled HTML table.
        3. In all other conditions, it prints a plain-text table.
    """
    formats = formats or {}

    # Step 1 - Capture mode.
    # Keep a copy of the table. Do not display it.
    if _CAPTURE is not None:
        _CAPTURE.append(("table", title, df.copy(), dict(formats)))
        return

    # Step 2 - Jupyter notebook.
    # Display an HTML table without the index column.
    # The title is bold and at the top left.
    if _in_notebook():
        try:
            from IPython.display import display

            caption_style = {
                "selector": "caption",
                "props": "caption-side: top; font-weight: bold; "
                         "font-size: 1.05em; text-align: left; padding: 4px 0;",
            }
            header_style = {
                "selector": "th",
                "props": "text-align: center; padding: 3px 8px;",
            }
            cell_style = {
                "selector": "td",
                "props": f"text-align: {align}; padding: 2px 8px; vertical-align: top;",
            }

            sty = (df.style
                   .format(formats, na_rep="")      # Missing values show as empty cells.
                   .hide(axis="index")
                   .set_caption(title)
                   .set_table_styles([caption_style, header_style, cell_style]))
            display(sty)
            return
        except Exception:
            # If the HTML table fails, go to step 3.
            pass

    # Step 3 - Plain text.
    # Change each formatted column into text. Missing values become empty text.
    out = df.copy()
    for col, f in formats.items():
        if col in out:
            # Note: "f=f" keeps the format of this column.
            # Without it, all columns use the format of the last column.
            out[col] = out[col].map(lambda v, f=f: "" if pd.isna(v) else f.format(v))

    if title:
        print(f"\n{title}")
    print(out.to_string(index=False, na_rep=""))


# ---- 3.4  Display a two-column table ----------------------------------

def show_rows(rows, title=""):
    """Display a list of (item, value) pairs as a table with two columns.

    Example: show_rows([("Pipe length [m]", 12.0), ("Salt", "Solar salt")])
    """
    show(pd.DataFrame(rows, columns=["item", "value"]), title)


# =====================================================================
#  PART 4 - PLOT STYLE
# =====================================================================
# All plots have the same style as the loop drawing:
# bold text, thick lines, a dark grid and a legend with a frame.

# ---- 4.1  Style settings -----------------------------------------------

INK = "#111111"    # Almost black. This is the color of text, ticks and frames.

ENGINEERING_RC = {
    # Text
    "font.family": "DejaVu Sans",
    "font.size": 12.5,
    "font.weight": "bold",
    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
    "axes.titlesize": 13.5,
    "axes.labelsize": 12.5,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11.5,
    # Line widths
    "axes.linewidth": 1.2,
    "xtick.major.width": 1.2,
    "ytick.major.width": 1.2,
    # Background colors
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    # Text and frame colors
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.edgecolor": INK,
}


# ---- 4.2  Apply the style to a plot function ------------------------------

def engineering_plot(func):
    """Decorator. Apply the ENGINEERING_RC style to a plot function.
    Put "@engineering_plot" on the line above a plot function.
    The style applies only while that function runs.
    The global matplotlib settings do not change.
    """
    import functools

    @functools.wraps(func)          # Keep the name and docstring of func.
    def wrapper(*args, **kwargs):
        import matplotlib.pyplot as plt
        with plt.rc_context(ENGINEERING_RC):
            return func(*args, **kwargs)

    return wrapper


# ---- 4.3  Grid, ticks and axis labels -----------------------------------

def style_axes(ax, xlabel=None, ylabel=None):
    """Apply the grid, ticks and axis labels to one plot.
    The major grid is dark. The minor grid is light.
    The axis labels are in upper case, but the units do not change.
    Example: "Pressure [kPa g]" becomes "PRESSURE [kPa g]".
    """
    from matplotlib.ticker import AutoMinorLocator

    # Add minor ticks between the major ticks.
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())

    # Draw the grid behind the data lines.
    ax.grid(which="major", color="#7a7a7a", lw=0.9)
    ax.grid(which="minor", color="#bdbdbd", lw=0.5)
    ax.set_axisbelow(True)

    # Make the ticks and the frame thicker.
    ax.tick_params(which="both", direction="out", width=1.2)
    for sp in ax.spines.values():
        sp.set_linewidth(1.2)

    def up(t):
        """Change the words to upper case. Do not change the units in [ ]."""
        if " [" in t:
            words, units = t.rsplit(" [", 1)
            return words.upper() + " [" + units
        return t.upper()

    if xlabel:
        ax.set_xlabel(up(xlabel), labelpad=6)
    if ylabel:
        ax.set_ylabel(up(ylabel), labelpad=6)


# ---- 4.4  Legend ------------------------------------------------------------

def style_legend(ax, handles=None, labels=None, loc="best"):
    """Add a legend with a black frame and bold text.
    If you do not give handles and labels, matplotlib finds them from the plot.
    The function gives the legend object as the result.
    """
    legend_style = dict(loc=loc, frameon=True, fancybox=False, edgecolor=INK,
                        framealpha=1.0, borderpad=0.7)

    if handles is None:
        leg = ax.legend(**legend_style)
    else:
        leg = ax.legend(handles, labels, **legend_style)

    leg.get_frame().set_linewidth(1.2)
    for t in leg.get_texts():
        t.set_fontweight("bold")
    return leg


# ---- 4.5  Mark the heat exchanger (HX) on a plot ----------------------

def mark_hx(ax, cells, label=True):
    """Draw two dashed lines at the start and the end of the HX section.
    Use this function on plots that show a value along the loop length.
    Each cell is a dict with these keys:
        "x_start"  The start position of the cell, in m.
        "x_end"    The end position of the cell, in m.
        "is_hx"    True if the cell is in the heat exchanger.
    If no cell is in the HX, the function does nothing.
    """
    # Find the first and the last position of the HX cells.
    xs = ([c["x_start"] for c in cells if c["is_hx"]]
          + [c["x_end"] for c in cells if c["is_hx"]])
    if not xs:
        return
    x0, x1 = min(xs), max(xs)

    # Draw a blue dashed line at each end of the HX.
    for xv in (x0, x1):
        ax.axvline(xv, color="#1f4e9a", lw=1.4, ls="--", zorder=1)

    # Write "HX" at the top of the plot, between the two lines.
    # The x position is in data units. The y position is a fraction of the plot height.
    if label:
        ax.annotate("HX", (0.5 * (x0 + x1), 1.0),
                    xycoords=("data", "axes fraction"),
                    xytext=(0, -4), textcoords="offset points",
                    ha="center", va="top", fontsize=11, fontweight="bold",
                    color="#1f4e9a")