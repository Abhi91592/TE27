"""
drawing.py
==========
This file makes the drawings of the UCF molten salt loop.
It makes drawings only. It does not do calculations.

    draw_views(my_loop)                    Make the true TOP, FRONT and RIGHT-SIDE views.
                                           Each view is one image. All views have the same
                                           width and the same scale. Each view has a grid, a legend,
                                           the tape heaters, the TC bubbles, the unions, the tank and the HX.
    draw_views(my_loop, save="loop.png")   Also save loop_top.png, loop_front.png and loop_side.png.
    draw_loop(my_loop)                     Make the old unfolded side view
                                           (the pieces are put in a line, in flow sequence).

Axes:
    x = along the loop (left to right in the front view).
    y = toward the back.
    z = up.
    x = 0 and y = 0 are at the tank centre.
The plan directions come from Straight(..., heading=...) and
HXCoil(..., heading=..., coil_side=...) in Cell 3.

Contents:
    Part 1  Unfolded side view   _draw_path
    Part 2  Draw one view        draw_loop
    Part 3  Three true views     _vec, _path3d, draw_views

Note: this file uses private functions of loop.py (_direction, _turn, _dir3, _bend3).
If you change these functions in loop.py, examine this file also.
"""
import numpy as np

from common import INCH, value_at
from loop import (Straight, Bend, Fitting, Thermocouple, PressureTap, KLoss,
                  _direction, _turn, _dir3, _bend3)


# =====================================================================
#  PART 1 - UNFOLDED SIDE VIEW: THE PATH, PIECE BY PIECE
# =====================================================================
# The unfolded side view shows the true heights.
# The horizontal runs are put one after the other, in flow sequence.
def _draw_path(loop):
    """Walk along the pieces and make the items to draw.

    The result is three lists:
        lines       One dict for each tube piece. Keys: "xs", "zs" (the points),
                    "kind" ("tube", "heater" or "hx"), "name", "power", "piece" (index), "coils".
                    A coiled HX also has "box" = (x0, x1, z_low, z_high).
        markers     One tuple for each point item: (type, x, z, name).
                    type is "tc" (thermocouple), "pt" (pressure tap), "fit" (fitting) or "k" (K loss).
        side_turns  One tuple for each bend that turns sideways: (x, z, angle).
                    Note: draw_loop() does not use side_turns at this time.
    """
    parts = loop.parts
    # The direction of each straight piece in the side view [degrees]. Other pieces have None.
    inclines = [_direction(p.incline, p.back) if isinstance(p, Straight) else None for p in parts]

    def neighbour(i, step):
        """Find the direction of the nearest straight piece before or after piece i.

        step = -1: look before piece i. step = +1: look after piece i.
        If there is no straight piece, the result is 0 (horizontal).
        """
        j = i + step
        while 0 <= j < len(parts):
            if inclines[j] is not None:
                return inclines[j]
            j += step
        return 0.0

    # Start at the pump outlet (x = 0, z = z0). Walk along the pieces in flow sequence.
    x, z = 0.0, loop.z0
    lines, markers, side_turns = [], [], []
    for i, p in enumerate(parts):
        # ---- Straight piece: move by its length in its direction ----
        if isinstance(p, Straight):
            a = np.radians(_direction(p.incline, p.back))
            x1, z1 = x + p.length * np.cos(a), z + p.length * np.sin(a)
            # A coiled HX (plan_span is not None) shows as a level box with the width plan_span.
            if p.plan_span is not None:                        # coil: level box, inlet top-left, exit bottom-right
                sgn = 1 if np.cos(a) >= 0 else -1
                x1 = x + sgn * p.plan_span
                lines.append({"xs": [x, x1], "zs": [z, z1], "kind": "hx", "name": p.name, "power": 0.0,
                              "piece": i, "coils": p.coil["coils"] if p.coil else None,
                              "box": (x, x1, min(z, z1), max(z, z1))})
                x, z = x1, z1
                continue
            # The type sets the drawing: "heater" (tape heater power > 0), "hx" or "tube".
            kind = "heater" if value_at(p.heater_W) > 0 else ("hx" if p.hx else "tube")
            lines.append({"xs": [x, x1], "zs": [z, z1], "kind": kind, "name": p.name,
                          "power": value_at(p.heater_W), "piece": i,
                          "coils": p.coil["coils"] if p.coil else None})
            x, z = x1, z1
        # ---- Bend ----
        elif isinstance(p, Bend):
            # Find the directions before (p1) and after (p2) the bend.
            # d = the turn angle in the side view.
            R = (loop.bend_R_in if p.R_in is None else p.R_in) * INCH
            p1, p2 = neighbour(i, -1), neighbour(i, +1)
            d = _turn(p1, p2)
            a1, a2 = np.radians(p1), np.radians(p1 + d)
            if np.isclose(d, 0.0):
                # turn only in plan view: invisible from the side, advance by the arc length
                L = R * np.radians(p.angle)
                x1, z1 = x + L * np.cos(a1), z + L * np.sin(a1)
                lines.append({"xs": [x, x1], "zs": [z, z1], "kind": "tube", "name": "bend", "piece": i})
                side_turns.append((0.5 * (x + x1), 0.5 * (z + z1), p.angle))
                x, z = x1, z1
            else:
                # The bend turns in the side view. Draw an arc with the radius R from direction a1 to a2.
                # s gives the turn direction (+1 or -1).
                s = np.sign(a2 - a1)
                cx, cz = x - s * R * np.sin(a1), z + s * R * np.cos(a1)        # arc centre
                th = np.linspace(a1, a2, 30)
                xs, zs = cx + s * R * np.sin(th), cz - s * R * np.cos(th)
                if p.sideways:                                  # 3-D bend: use its true height change
                    prv = [q for q in parts[:i] if isinstance(q, Straight)]
                    nxt = [q for q in parts[i + 1:] if isinstance(q, Straight)]
                    if prv and nxt:
                        dz3 = _bend3(_dir3(prv[-1]), _dir3(nxt[0]), R, p.angle)[1]
                        zs = zs + np.linspace(0, 1, len(zs)) * (dz3 - (zs[-1] - zs[0]))
                lines.append({"xs": list(xs), "zs": list(zs), "kind": "tube", "name": "bend", "piece": i})
                if p.sideways:
                    side_turns.append((xs[15], zs[15], p.angle))
                x, z = xs[-1], zs[-1]
        # ---- Point items: keep the position as a marker. They do not move the position. ----
        elif isinstance(p, Thermocouple):
            markers.append(("tc", x, z, p.name))
        elif isinstance(p, PressureTap):
            markers.append(("pt", x, z, p.name))
        elif isinstance(p, Fitting):
            markers.append(("fit", x, z, p.name or p.kind))
        elif isinstance(p, KLoss):
            markers.append(("k", x, z, p.name))
    return lines, markers, side_turns


# =====================================================================
#  PART 2 - DRAW ONE VIEW
# =====================================================================
def draw_loop(loop, figsize=(11, 8.4), label_pieces=False, label_min_m=0.2, save=None,
              path=None, tank_xc=None, xlabel="HORIZONTAL DISTANCE ALONG THE LOOP, UNFOLDED [m]", xlim=None,
              font_size=12.5, plan=False, tank_c=None, ylabel=None, title=None, th_labels=True):
    """Draw one view of the loop in an engineering style.

    The default view is the unfolded side view:
    the heights are true, and the horizontal runs are put in flow sequence.
    The drawing has single-line tubes, ISA instrument bubbles, union symbols,
    the HX shell and the height grid.

    Arguments:
        loop          The LoopLayout.
        figsize       The size of the figure [inch].
        label_pieces  True = write the name of each tube piece (use it to examine Cell 3).
        label_min_m   Pieces shorter than this length [m] get no name.
        save          A file name. If you give it, the function saves the figure (200 dpi).
        path          The items to draw. draw_views() gives them for the true views.
                      None = use the unfolded side view (_draw_path).
        tank_xc       The x position of the tank centre (from draw_views).
        xlabel        The text of the x axis.
        xlim          The range of the x axis (from draw_views, for the same scale).
        font_size     The font size. All text sizes change with it.
        plan          True = the path is a top view (the second coordinate is y).
                      Then the tank is drawn in plan at tank_c.
        tank_c        The (x, y) position of the tank centre in the top view.
        ylabel        The text of the y axis. None = "HEIGHT ABOVE ... [m]".
        title         The title above the drawing.
        th_labels     True = write the names of the tape heaters.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Circle, Polygon

    # Get the items to draw. draw_views() gives its own items (true views).
    # Otherwise, use the unfolded side view.
    lines, markers, side_turns = path if path is not None else _draw_path(loop)
    # INK = almost black. MID = dark grey.
    INK, MID = "#111111", "#333333"
    FS = float(font_size)                                    # all text scales with this
    SC = FS / 12.5
    # Style settings. They apply only in this function.
    rc = {"font.family": "DejaVu Sans", "font.size": FS, "font.weight": "bold", "hatch.linewidth": 0.5,
          "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
          "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
          "axes.edgecolor": INK}

    with plt.rc_context(rc):
        # All the x and z values of the path. They set the size of the drawing.
        x_all = np.array([v for L in lines for v in L["xs"]])
        z_all = np.array([v for L in lines for v in L["zs"]])
        if plan:                                             # top view: full width, height to fit the plan
            # Find the height of the top view from the plan extent (tubes, HX racetrack and tank).
            # Then the top view has the same scale as the front view.
            tk_ = getattr(loop, "tank", None)
            ext = [z_all.min(), z_all.max()]
            for L in lines:
                if L.get("ring") is not None:
                    ext += [L["ring"][:, 1].min(), L["ring"][:, 1].max()]
            if tk_ is not None and tank_c is not None:
                rW_ = 0.5 * (tk_["frame_W"] or tk_["plate_D"] or tk_["D"])
                ext += [tank_c[1] - rW_ - 0.12, tank_c[1] + rW_]
            ylim_p = (min(ext) - 0.12, max(ext) + 0.25)
            xl_ = xlim if xlim is not None else (min(x_all.min(), 0) - 0.45, max(x_all.max(), 0) + 0.25)
            ax_w = 0.87 * figsize[0]
            ax_h = ax_w * (ylim_p[1] - ylim_p[0]) / (xl_[1] - xl_[0])
            bot_in = 1.1 + 0.16 * FS                         # x label + legend strip under the plot [inch]
            top_in = 0.9 if title else 0.3
            fig_h = ax_h + bot_in + top_in
            fig = plt.figure(figsize=(figsize[0], fig_h), facecolor="white")
            ax = fig.add_axes([0.11, bot_in / fig_h, 0.87, ax_h / fig_h])
        else:
            # Side or front view: use the given figure size.
            fig = plt.figure(figsize=figsize, facecolor="white")
            ax = fig.add_axes([0.11, 0.09, 0.87, 0.85 if title else 0.89])
        # Use the same scale on the two axes. The axes stay off until the grid is drawn (at the end).
        ax.set_aspect("equal")
        ax.axis("off")
        if title:
            ax.set_title(title, fontsize=FS + 4, fontweight="bold", loc="center", pad=14)
        # cx, cz = the centre of the loop. The labels go outside, away from this centre.
        cx, cz = x_all.mean(), z_all.mean()            # loop centre: labels go outside
        xmin, xmax = min(x_all.min(), 0), max(x_all.max(), 0)
        zmax = z_all.max()
        zs = loop.z_salt
        # span = the size of the drawing. off = the usual distance of a label from the tube.
        span = max(xmax - xmin, zmax - min(z_all.min(), zs))
        off = 0.035 * span                              # label / bubble offset

        def outward(xm, zm, dx, dz):
            """Give the unit normal of the direction (dx, dz). The normal points away from the loop centre."""
            n = np.array([-dz, dx]) / (np.hypot(dx, dz) or 1.0)
            return n if np.dot(n, [xm - cx, zm - cz]) >= 0 else -n

        def local_dir(xp, zp):
            """Find the direction of the tube line that is nearest to the point (xp, zp).

            If there is no line, the result is (1, 0).
            """
            best, d = None, 1e9
            for L in lines:
                for k in range(len(L["xs"]) - 1):
                    xa, za, xb, zb = L["xs"][k], L["zs"][k], L["xs"][k + 1], L["zs"][k + 1]
                    t = np.clip(np.dot([xp - xa, zp - za], [xb - xa, zb - za]) /
                                max((xb - xa) ** 2 + (zb - za) ** 2, 1e-12), 0, 1)
                    dd = np.hypot(xa + t * (xb - xa) - xp, za + t * (zb - za) - zp)
                    if dd < d and np.hypot(xb - xa, zb - za) > 1e-9:
                        best, d = (xb - xa, zb - za), dd
            return best or (1.0, 0.0)

        # ---- tank, salt, pump ----
        # x_ret = the x position of the return outlet (the end of the path).
        x_ret = lines[-1]["xs"][-1]
        if plan:
            # Top view: draw the frame (dashed square), the top plate (grey circle)
            # and the salt well (dotted circle).
            tk_ = getattr(loop, "tank", None)
            if tk_ is not None and tank_c is not None:
                c_ = tank_c
                if tk_["frame_W"]:
                    fW = tk_["frame_W"]
                    ax.add_patch(Rectangle((c_[0] - fW / 2, c_[1] - fW / 2), fW, fW, fc="none", ec=INK, lw=1.0,
                                           ls=(0, (6, 3)), zorder=1))
                if tk_["plate_D"]:
                    ax.add_patch(Circle(c_, tk_["plate_D"] / 2, fc="#d9d9d9", ec=INK, lw=1.2, hatch="////",
                                        zorder=1))
                ax.add_patch(Circle(c_, tk_["D"] / 2, fc="#f4ead2", ec=INK, lw=1.2, hatch="....", zorder=1))
                ax.text(c_[0], c_[1] - 0.5 * (tk_["frame_W"] or tk_["D"]) - 0.04, "SALT TANK", ha="center",
                        va="top", fontsize=FS, fontweight="bold", color=INK, zorder=9)
            tank_bottom = None
        elif getattr(loop, "tank", None) is not None:          # tank to scale: real ID, depth and top height
            tk = loop.tank
            xc = 0.5 * (0.0 + x_ret) if tank_xc is None else tank_xc
            tx0, tx1 = xc - tk["D"] / 2, xc + tk["D"] / 2
            tank_bottom, lid = tk["z_bottom"], tk["z_top"]
        else:
            # There is no tank data. Draw an estimated tank around the pump outlet and the return outlet.
            tank_bottom = min(z_all.min(), loop.z0) - 0.22
            tx0, tx1 = min(0.0, x_ret) - 0.14, max(0.0, x_ret) + 0.14
            spans = getattr(loop, "tape_spans", [])
            lid_cands = [L["zs"][0] for L in lines if spans and L["piece"] == spans[0][1]]
            if lid_cands and lid_cands[0] > zs:                 # tape heaters start at the tank lid
                lid = lid_cands[0]
            else:
                lid = max(0.015, 0.5 * lines[0]["zs"][-1])
        if not plan:
            # Side or front view: draw the salt (dotted fill), the tank wall with its dish bottom,
            # the top plate or the lid, and the frame with the floor.
            hd = loop.tank["h_dish"] if getattr(loop, "tank", None) is not None else 0.0
            xr = np.linspace(tx0, tx1, 81)
            R_ = (tx1 - tx0) / 2
            # The dish bottom is a curve with the depth h_dish.
            zr = tank_bottom + hd * (1 - np.sqrt(np.clip(1 - ((xr - 0.5 * (tx0 + tx1)) / R_) ** 2, 0, 1)))
            ax.fill_between(xr, zr, np.full_like(xr, zs), where=zs > zr, facecolor="#f4ead2", edgecolor="none",
                            hatch="....", zorder=0)
            ax.plot(np.r_[tx0, xr, tx1], np.r_[lid, zr, lid], color=INK, lw=1.2, zorder=1)
            tk_ = getattr(loop, "tank", None)
            z_plate = tk_["z_lid"] if tk_ is not None else lid
            if tk_ is not None and z_plate > lid + 1e-4:                                     # top plate (band)
                pD = tk_["plate_D"] or (tx1 - tx0 + 0.04)
                xc_ = 0.5 * (tx0 + tx1)
                ax.add_patch(Rectangle((xc_ - pD / 2, lid), pD, z_plate - lid, fc="#d9d9d9", ec=INK, lw=1.2,
                                       hatch="////", zorder=1))
            else:
                ax.plot([tx0 - 0.02, tx1 + 0.02], [lid, lid], color=INK, lw=2.0, zorder=1)      # lid
            if tk_ is not None and tk_["frame_W"]:                                            # frame + floor (datum)
                fW, xc_ = tk_["frame_W"], 0.5 * (tx0 + tx1)
                ax.add_patch(Rectangle((xc_ - fW / 2, 0.0), fW, lid, fc="none", ec=INK, lw=1.0, ls=(0, (6, 3)),
                                       zorder=1))
                gx0, gx1 = xc_ - fW / 2 - 0.08, xc_ + fW / 2 + 0.08
                ax.plot([gx0, gx1], [0.0, 0.0], color=INK, lw=2.0, zorder=1)
                ax.add_patch(Rectangle((gx0, -0.035), gx1 - gx0, 0.035, fc="none", ec="none", hatch="////",
                                       zorder=0))
                tank_bottom = min(tank_bottom, 0.0)
            # Line at the salt surface.
            ax.plot([tx0, tx1], [zs, zs], color=MID, lw=0.7, zorder=1)
            # salt-level symbol
            xv = tx1 - 0.05
            ax.add_patch(Polygon([[xv - 0.018, zs + 0.03], [xv + 0.018, zs + 0.03], [xv, zs]],
                                 closed=True, fc="white", ec=INK, lw=0.7, zorder=3))
            ax.text((tx0 + tx1) / 2, tank_bottom - (0.05 if tank_bottom <= 0 else 0.04), "SALT TANK", ha="center", va="top",
                    fontsize=FS, fontweight="bold", color=INK)
        # ---- tube (single line) ----
        # Draw each tube piece as one thick line. The coiled HX pieces are drawn in the next part.
        for L in lines:
            if L.get("box") or L.get("ring") is not None:      # coil drawn separately below
                continue
            ax.plot(L["xs"], L["zs"], color=INK, lw=3.2, solid_capstyle="round",
                    solid_joinstyle="round", zorder=3)

        # ---- heaters (hatched band) and HX (shell) ----
        # hx_labels and hx_boxes keep the positions of the HX labels and outlines.
        # The other labels use them to stay clear of the HX.
        hx_labels, hx_boxes = [], []
        import matplotlib.patches
        # w = half the width of the HX shell band.
        w = 0.022 * span
        for L in lines:
            if L["kind"] not in ("heater", "hx"):
                continue
            if L.get("ring") is not None:                       # coiled HX seen from above: racetrack
                rg = L["ring"]
                ax.add_patch(Polygon(rg, closed=True, fc="#e6eef6", ec=INK, lw=1.2, zorder=2))
                cen = rg.mean(0)
                for k in range(1, (L.get("coils") or 1) + 1):  # coil turns (inner racetracks)
                    f_ = 1 - 0.22 * k
                    ax.add_patch(Polygon(cen + f_ * (rg - cen), closed=True, fc="none", ec=INK, lw=1.0, zorder=3))
                # ring_ends = the two ends of the coil.
                # If they are not given, use the ring points that are nearest to the ports.
                ends_ = L.get("ring_ends") or [rg[np.argmin(np.hypot(rg[:, 0] - x_, rg[:, 1] - z_))]
                                                for x_, z_ in zip(L["xs"], L["zs"])]
                for (xe, ze) in zip(L["xs"], L["zs"]):           # header ports, piped square into the coil
                    P_ = np.array([xe, ze])
                    E_ = min(ends_, key=lambda e: np.hypot(*(e - P_)))          # nearest coil end
                    hd = np.array(ends_[0]) - np.array(ends_[1]); hd = hd / (np.hypot(*hd) or 1.0)
                    nd = np.array([-hd[1], hd[0]])
                    C_ = P_ + nd * np.dot(E_ - P_, nd)                         # straight back, then along
                    ax.plot([xe, C_[0], E_[0]], [ze, C_[1], E_[1]], color=INK, lw=3.2,
                            solid_capstyle="round", solid_joinstyle="round", zorder=3)
                    ax.add_patch(Rectangle((xe - 0.018, ze - 0.018), 0.036, 0.036, fc="#555555", ec=INK, zorder=4))
                hx_boxes.append((rg[:, 0].min(), rg[:, 0].max(), rg[:, 1].min(), rg[:, 1].max()))
                xm = cen[0] + 0.5 * (rg[:, 0].max() - rg[:, 0].min())      # label below-right, on a leader
                zm = rg[:, 1].min() - 0.22 - 0.4 * off
                hx_labels.append(np.array([xm, zm]))
                ax.plot([cen[0], xm - 0.15], [rg[:, 1].min(), zm + 0.02], color=INK, lw=0.8, zorder=8)
                ax.text(xm, zm, "HEAT EXCHANGER", ha="center", va="top", fontsize=FS - 2,
                        color=INK, fontweight="bold", zorder=9, bbox=dict(fc="white", ec="none", pad=1.0, alpha=0.9))
                continue
            if L.get("box"):                                    # coiled HX: inlet top-left, exit bottom-right
                bx0, bx1, z_lo, z_hi = L["box"]
                xl, xr = min(bx0, bx1), max(bx0, bx1)
                pad = max(0.025, 0.5 * (0.14 - (z_hi - z_lo)))  # ports just inside the top / bottom edges
                bot, top = z_lo - pad, z_hi + pad
                ax.add_patch(Rectangle((xl, bot), xr - xl, top - bot, fc="#e6eef6", ec=INK, lw=1.2, zorder=2))
                nc = L.get("coils") or 1
                for k in range(nc):                             # coil turns (schematic racetracks)
                    zc = bot + (top - bot) * (k + 1) / (nc + 1)
                    hh = 0.32 * (top - bot) / (nc + 1)
                    ax.add_patch(matplotlib.patches.FancyBboxPatch(
                        (xl + 0.03, zc - hh), (xr - xl) - 0.06, 2 * hh,
                        boxstyle=f"round,pad=0,rounding_size={hh:.3f}", fc="none", ec=INK, lw=1.0, zorder=3))
                zin, zout = L["zs"][0], L["zs"][1]                # port stubs: in at left, out at right
                if L.get("ports_side"):                         # both ports on one side (side view)
                    sg = 1.0 if bx1 > bx0 else -1.0
                    for zp in (zin, zout):
                        ax.plot([bx0, bx0 + 0.035 * sg], [zp, zp], color=INK, lw=3.2, zorder=4)
                else:
                    ax.plot([bx0, bx0 + 0.035 * np.sign(bx1 - bx0)], [zin, zin], color=INK, lw=3.2, zorder=4)
                    ax.plot([bx1, bx1 - 0.035 * np.sign(bx1 - bx0)], [zout, zout], color=INK, lw=3.2, zorder=4)
                hx_boxes.append((xl, xr, bot, top))
                if L.get("ports_side"):                         # side view: label beside the box
                    xm, zm = xr + 0.6 * off, 0.5 * (bot + top)
                    hx_labels.append(np.array([xm, zm]))
                    ax.text(xm, zm, "HEAT EXCHANGER\n" + (f"({nc}-COIL TUBE-IN-TUBE)" if L.get("coils") else ""),
                            ha="left", va="center", fontsize=FS, color=INK, fontweight="bold", linespacing=1.3)
                    continue
                xm, zm = 0.5 * (xl + xr), bot - 1.2 * off      # label under the box (clear of TC-2)
                hx_labels.append(np.array([xm, zm]))
                ax.text(xm, zm, "HEAT EXCHANGER\n" + (f"({nc}-COIL TUBE-IN-TUBE)" if L.get("coils") else ""),
                        ha="center", va="top", fontsize=FS, color=INK, fontweight="bold", linespacing=1.3)
                continue
            # Straight HX or heater: draw a band along the tube. n = the unit normal of the tube.
            (xa, xb), (za, zb) = L["xs"][:2], L["zs"][:2]
            dx, dz = xb - xa, zb - za
            n = np.array([-dz, dx]) / np.hypot(dx, dz)
            hw = w if L["kind"] == "hx" else 0.6 * w
            poly = [[xa + n[0] * hw, za + n[1] * hw], [xb + n[0] * hw, zb + n[1] * hw],
                    [xb - n[0] * hw, zb - n[1] * hw], [xa - n[0] * hw, za - n[1] * hw]]
            if L["kind"] == "hx":
                # HX: light-blue shell with end caps and a label.
                ax.add_patch(Polygon(poly, closed=True, fc="#e6eef6", ec=INK, lw=1.0, zorder=2))
                for (xe, ze) in ((xa, za), (xb, zb)):                       # shell end caps
                    ax.plot([xe + n[0] * hw * 1.25, xe - n[0] * hw * 1.25],
                            [ze + n[1] * hw * 1.25, ze - n[1] * hw * 1.25], color=INK, lw=1.4, zorder=3)
                u = outward((xa + xb) / 2, (za + zb) / 2, dx, dz)
                xm, zm = (xa + xb) / 2 - u[0] * (hw + 1.9 * off), (za + zb) / 2 - u[1] * (hw + 1.9 * off)
                hx_labels.append(np.array([xm, zm]))
                ax.text(xm, zm, ("HEAT EXCHANGER\n" + (f"({L['coils']}-COIL TUBE-IN-TUBE)" if L.get("coils")
                                               else "SALT / sCO\u2082 TUBE-IN-TUBE")),
                        ha="center", va="center", fontsize=FS, color=INK, fontweight="bold", linespacing=1.3)
            else:
                # Tape heater (old style): hatched band and a power label.
                ax.add_patch(Polygon(poly, closed=True, fc="none", ec=INK, lw=0.6, hatch="////", zorder=2))
                u = outward((xa + xb) / 2, (za + zb) / 2, dx, dz)
                ax.text((xa + xb) / 2 + u[0] * 2.2 * off, (za + zb) / 2 + u[1] * 2.2 * off,
                        f"HTR  {L['power']:.0f} W", ha="center", va="center", fontsize=FS,
                        rotation=np.degrees(np.arctan2(dz, dx)) % 180 if abs(dx) > 1e-9 else 90,
                        color=INK, fontweight="bold")

        def bubble_dir(xm_, zm_, dx_, dz_):
            """Find the direction of a TC bubble from its tube.

            On a vertical tube, the bubble goes to the side (away from the loop centre).
            On a horizontal or a sloped tube, the bubble goes up.
            If an HX box is just above the point, the bubble goes down.
            """
            if abs(dx_) < 0.2 * abs(dz_):
                return np.array([np.sign(xm_ - cx) or -1.0, 0.0])
            for (xl_, xr_, bot_, _) in hx_boxes:
                if xl_ - 0.12 < xm_ < xr_ + 0.12 and bot_ > zm_ - 0.01 and bot_ - zm_ < 0.6:
                    return np.array([0.0, -1.0])
            return np.array([0.0, 1.0])

        # ---- tape heaters: wrap drawn along the covered tube ----
        # TAPE = the colour of the tape heaters (red).
        TAPE = "#b22222"
        bubbles, th_placed = [], []                              # TC bubbles / TH labels (to keep labels clear)
        # First, find the positions of the TC bubbles. The tape heater labels must stay clear of them.
        for kind_, xm_, zm_, _ in markers:
            if kind_ in ("tc", "pt"):
                dx_, dz_ = local_dir(xm_, zm_)
                o_ = bubble_dir(xm_, zm_, dx_, dz_)
                bubbles.append(np.array([xm_, zm_]) + o_ * (2.4 * off + 0.078))
        # For each tape heater, collect the points of the tube that it covers (one point each 4 mm).
        for th, i0, i1, _ in getattr(loop, "tape_spans", []):
            px, pz = [], []
            for L in lines:
                if i0 <= L["piece"] <= i1:
                    for k in range(len(L["xs"]) - 1):
                        n_ = max(2, int(np.hypot(L["xs"][k + 1] - L["xs"][k], L["zs"][k + 1] - L["zs"][k]) / 0.004))
                        px += list(np.linspace(L["xs"][k], L["xs"][k + 1], n_, endpoint=False))
                        pz += list(np.linspace(L["zs"][k], L["zs"][k + 1], n_, endpoint=False))
            if len(px) < 3:
                continue
            # Draw a sine wave along the tube (amplitude 24 mm, pitch 45 mm). This shows the tape wrap.
            P_ = np.c_[px, pz]
            d_ = np.gradient(P_, axis=0)
            nrm = np.c_[-d_[:, 1], d_[:, 0]] / np.maximum(np.hypot(d_[:, 0], d_[:, 1]), 1e-12)[:, None]
            sarc = np.r_[0, np.cumsum(np.hypot(np.diff(P_[:, 0]), np.diff(P_[:, 1])))]
            amp, pitch = 0.024, 0.045
            wave = amp * np.sin(2 * np.pi * sarc / pitch)
            ax.plot(P_[:, 0] + nrm[:, 0] * wave, P_[:, 1] + nrm[:, 1] * wave, color=TAPE, lw=1.4, zorder=4)
            for e in (0, -1):                                        # end bands
                ax.plot([P_[e, 0] - nrm[e, 0] * amp * 1.5, P_[e, 0] + nrm[e, 0] * amp * 1.5],
                        [P_[e, 1] - nrm[e, 1] * amp * 1.5, P_[e, 1] + nrm[e, 1] * amp * 1.5],
                        color=TAPE, lw=2.4, zorder=4)
            # Find a position for the label. Try the middle first, then positions nearer to the ends.
            # Use the first position that is clear of the TC bubbles, the other tape labels and the HX labels.
            for frac in (0.5, 0.65, 0.35, 0.8, 0.2, 0.9, 0.1):  # first spot clear of TC bubbles and labels
                k = int(frac * (len(px) - 1))
                u = outward(px[k], pz[k], d_[k, 0], d_[k, 1])
                lab = np.array([px[k] - u[0] * 2.4 * off, pz[k] - u[1] * 2.4 * off])
                if all(np.hypot(*(lab - b)) > 0.22 * SC for b in bubbles) and \
                        all(abs(lab[0] - t_[0]) > 0.16 * SC or abs(lab[1] - t_[1]) > 0.09 * SC for t_ in th_placed) and \
                        all(abs(lab[0] - hl[0]) > 0.5 * SC + 0.12 or not (hl[1] - 0.2 * SC - 0.06 < lab[1] < hl[1] + 0.08)
                            for hl in hx_labels):
                    break
            Pw = value_at(th.power_W)
            # th_labels=False: do not write the tape heater labels.
            if not th_labels:
                continue
            th_placed.append(lab)
            ax.text(lab[0], lab[1],
                    th.name + (f"\n{Pw:.0f} W" if Pw > 0 else ""), ha="center", va="center",
                    fontsize=FS - 1, color=TAPE, fontweight="bold", zorder=8,
                    bbox=dict(fc="white", ec="none", pad=0.5))

        # ---- flow arrows on long straights ----
        # Add one arrow at 60 % of each straight that is 0.4 m or longer.
        # Do not add arrows on the bends or on the HX.
        for L in lines:
            if L["name"] == "bend" or L["kind"] == "hx":
                continue
            dx, dz = L["xs"][-1] - L["xs"][0], L["zs"][-1] - L["zs"][0]
            if np.hypot(dx, dz) < 0.4:
                continue
            u = np.array([dx, dz]) / np.hypot(dx, dz)
            n = np.array([-u[1], u[0]])
            tip = np.array([L["xs"][0] + 0.6 * dx, L["zs"][0] + 0.6 * dz]) + u * 0.035
            a = 0.075
            ax.add_patch(Polygon([tip, tip - u * a + n * a * 0.38, tip - u * a - n * a * 0.38],
                                 closed=True, fc=INK, ec=INK, lw=0.5, zorder=6))

        # ---- line labels, aligned with the pipe ----
        # Only if label_pieces=True. Pieces shorter than label_min_m get no label.
        # The text is never upside down.
        if label_pieces:
            for L in lines:
                if L["name"] == "bend" or L["kind"] in ("hx", "heater"):
                    continue
                dx, dz = L["xs"][-1] - L["xs"][0], L["zs"][-1] - L["zs"][0]
                if np.hypot(dx, dz) < label_min_m:
                    continue
                xm, zm = L["xs"][0] + 0.5 * dx, L["zs"][0] + 0.5 * dz
                u = outward(xm, zm, dx, dz)
                ang = np.degrees(np.arctan2(dz, dx))
                ang = ang - 180 if ang > 90 else (ang + 180 if ang < -90 else ang)
                ax.text(xm + u[0] * off * 0.9, zm + u[1] * off * 0.9, L["name"].upper(),
                        ha="center", va="center", rotation=ang, rotation_mode="anchor",
                        fontsize=FS - 1, color=MID)

        # ---- point items ----
        # placed keeps the bubble positions. A new bubble must not touch them.
        placed = []
        for kind, xm, zm, name in markers:
            dx, dz = local_dir(xm, zm)
            u = np.array([dx, dz]) / np.hypot(dx, dz)
            n = np.array([-u[1], u[0]])
            if kind == "fit":                                    # union: two ticks across the pipe
                h = 0.03
                for s_ in (-0.011, 0.011):
                    p = np.array([xm, zm]) + u * s_
                    ax.plot([p[0] - n[0] * h, p[0] + n[0] * h], [p[1] - n[1] * h, p[1] + n[1] * h],
                            color=INK, lw=1.6, zorder=5)
            elif kind in ("tc", "pt"):                           # ISA bubble on a leader
                # bubble straight up on sloped/flat pipe; sideways on vertical pipe; down under an HX box
                o = bubble_dir(xm, zm, dx, dz)
                r = 0.078 * max(1.0, SC)
                # y_lo, y_hi = the plot limits (top view only). A bubble must stay on the sheet.
                y_lo, y_hi = (ylim_p if plan else (-np.inf, np.inf))
                # Possible positions: outward first, then the other side, at five distances.
                cands = [np.array([xm, zm]) + sg * o * (2.4 * off + r + k_ * 2.4 * r)
                         for k_ in range(5) for sg in (1, -1)]  # outward first, then the other side
                bc = cands[0]
                for c_ in cands:                                 # keep clear of bubbles, stay on the sheet
                    if all(np.hypot(*(c_ - b_)) > 2.3 * r for b_ in placed) and y_lo + r < c_[1] < y_hi - r:
                        bc = c_
                        o = (c_ - np.array([xm, zm])) / np.hypot(*(c_ - np.array([xm, zm])))
                        break
                placed.append(bc)
                # Draw a leader line, a small circle on the tube, and the bubble with a horizontal line.
                # "TC" or "PT" is on the top half. The number is on the bottom half.
                ax.plot([xm, bc[0] - o[0] * r], [zm, bc[1] - o[1] * r], color=INK, lw=0.6, zorder=4)
                ax.plot(xm, zm, "o", ms=7, mfc="white", mec=INK, mew=1.4, zorder=6)
                ax.add_patch(Circle(bc, r, fc="white", ec=INK, lw=0.9, zorder=7))
                ax.plot([bc[0] - r, bc[0] + r], [bc[1], bc[1]], color=INK, lw=0.6, zorder=8)
                tag = "TC" if kind == "tc" else "PT"
                num = name.split("-")[-1] if "-" in name else name
                ax.text(bc[0], bc[1] + r * 0.42, tag, ha="center", va="center", fontsize=FS - 0.5,
                        fontweight="bold", zorder=9)
                ax.text(bc[0], bc[1] - r * 0.45, num, ha="center", va="center", fontsize=FS - 0.5, zorder=9)
            else:
                # Other items (K loss): a small x.
                ax.plot(xm, zm, "x", ms=5, color=INK, zorder=6)

        # ---- legend (bottom right) ----
        # The legend uses special symbols. Each handler class draws one symbol.
        from matplotlib.legend_handler import HandlerBase
        from matplotlib.lines import Line2D

        # Union symbol: a thick line with two short ticks across it.
        class _UnionHandler(HandlerBase):
            def create_artists(self, legend, orig, xd, yd, w, h, fs, trans):
                y = yd + h / 2
                art = [Line2D([xd, xd + w], [y, y], color=INK, lw=3.2, transform=trans)]
                for dx_ in (-2.2, 2.2):
                    xc_ = xd + w / 2 + dx_
                    art.append(Line2D([xc_, xc_], [y - h * 0.75, y + h * 0.75], color=INK, lw=1.8, transform=trans))
                return art

        # Thermocouple symbol: a thick line with a white circle.
        class _TCHandler(HandlerBase):
            def create_artists(self, legend, orig, xd, yd, w, h, fs, trans):
                y = yd + h / 2
                return [Line2D([xd, xd + w], [y, y], color=INK, lw=3.2, transform=trans),
                        Line2D([xd + w / 2], [y], marker="o", ms=8, mfc="white", mec=INK, mew=1.5,
                               transform=trans)]

        # Tape heater symbol: a thick line with a red wave.
        class _TapeHandler(HandlerBase):
            def create_artists(self, legend, orig, xd, yd, w, h, fs, trans):
                y = yd + h / 2
                xs_ = np.linspace(xd, xd + w, 60)
                return [Line2D([xd, xd + w], [y, y], color=INK, lw=3.2, transform=trans),
                        Line2D(xs_, y + h * 0.55 * np.sin(2 * np.pi * (xs_ - xd) / (w / 4)), color="#b22222",
                               lw=1.4, transform=trans)]

        # The legend finds each handler from these placeholder objects.
        h_union, h_tc, h_tape = object(), object(), object()
        handles = [h_union, h_tc,
                   Line2D([], [], color=INK, lw=0, marker=(3, 0, -90), ms=11),
                   Rectangle((0, 0), 1, 1, fc="#e6eef6", ec=INK, lw=1.0)]
        labels = ["COMPRESSION UNION", "THERMOCOUPLE (TC, IMMERSION)", "FLOW DIRECTION", "HEAT EXCHANGER"]
        if getattr(loop, "tape_spans", []):
            handles.append(h_tape)
            labels.append("TAPE HEATER")
        # Top view: the legend is below the plot. Other views: the legend is at the bottom right.
        leg_kw = (dict(loc="upper center", ncol=2, columnspacing=1.5,      # top view: legend under the plot
                       bbox_to_anchor=(0.5, -(0.35 + 0.035 * FS) / (ax.get_position().height * fig.get_size_inches()[1])))
                  if plan else dict(loc="lower right"))
        leg = ax.legend(handles, labels, **leg_kw, fontsize=FS - 2, frameon=True, fancybox=False,
                        edgecolor=INK, framealpha=1.0, borderpad=0.8, labelspacing=0.9, handlelength=3.0,
                        handler_map={h_union: _UnionHandler(), h_tc: _TCHandler(), h_tape: _TapeHandler()})
        leg.get_frame().set_linewidth(1.2)
        for t in leg.get_texts():
            t.set_fontweight("bold")

        # ---- grid with dimensions (m) ----
        # Turn on the axes. The major grid is each 0.5 m. The minor grid is each 0.1 m.
        from matplotlib.ticker import MultipleLocator
        ax.axis("on")
        ax.set_xlim(*(xlim if xlim is not None else (xmin - 0.45, xmax + 0.25)))
        if plan:
            ax.set_ylim(*ylim_p)
        else:
            ax.set_ylim(tank_bottom - 0.12 * max(1.0, SC) - (0.03 if SC > 1 else 0.0), zmax + 0.25)
        for a_ in (ax.xaxis, ax.yaxis):
            a_.set_major_locator(MultipleLocator(0.5))
            a_.set_minor_locator(MultipleLocator(0.1))
        ax.grid(which="major", color="#7a7a7a", lw=0.9)
        ax.grid(which="minor", color="#bdbdbd", lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(which="both", direction="out", labelsize=FS - 0.5, width=1.2)
        for sp in ax.spines.values():
            sp.set_linewidth(1.2)
        ax.set_xlabel(xlabel, fontsize=FS, labelpad=6, fontweight="bold")
        ax.set_ylabel(ylabel or f"HEIGHT ABOVE {loop.datum_label.upper()} [m]", fontsize=FS, labelpad=6,
                      fontweight="bold")

        # If a file name is given, save the figure (200 dpi). Then show it.
        if save:
            fig.savefig(save, dpi=200, facecolor="white")
        plt.show()


# =====================================================================
#  PART 3 - THREE TRUE VIEWS (TOP, FRONT AND RIGHT SIDE)
# =====================================================================
# The three views come from the true 3-D path of the loop.
# The 3-D path uses the incline and the heading of each piece.
def _vec(incline, heading):
    """Give the unit direction vector of a piece.

    incline  The angle above the horizontal [degrees]. +90 = up, -90 = down.
    heading  The angle in the plan view [degrees]. 0 = +x, 90 = +y (toward the back).
    """
    i, h = np.radians(incline), np.radians(heading)
    return np.array([np.cos(i) * np.cos(h), np.cos(i) * np.sin(h), np.sin(i)])


def _path3d(loop):
    """Walk along the pieces in 3-D.

    Axes: x = along the loop (as in the side view), y = toward the back, z = up.
    The result is three lists:
        polys     One dict for each tube piece. "pts" = the 3-D points (one row for each point).
        markers   One tuple for each point item: (type, 3-D position, name, tube direction).
        boxes     One dict for each coiled HX: the lead ends "a" and "b", the plan direction "h",
                  the direction toward the coil "n", the coil radius "R", the straight length,
                  the outer diameter and the number of coils.
    """
    parts = loop.parts
    # The 3-D direction of each straight piece. Other pieces have None.
    # If heading is not given: back=True gives 180 degrees (-x), otherwise 0 degrees (+x).
    dirs = [(_vec(p.incline, p.heading if p.heading is not None else (180.0 if p.back else 0.0))
             if isinstance(p, Straight) else None) for p in parts]

    def neighbour(i, step):
        """Find the direction of the nearest straight piece before or after piece i.

        step = -1: look before piece i. step = +1: look after piece i.
        If there is no straight piece, the result is +x.
        """
        j = i + step
        while 0 <= j < len(parts):
            if dirs[j] is not None:
                return dirs[j]
            j += step
        return np.array([1.0, 0.0, 0.0])

    # Start at the pump outlet (x = 0, y = 0, z = z0). d_now = the tube direction at the position.
    P = np.array([0.0, 0.0, loop.z0])
    polys, markers, boxes = [], [], []
    d_now = neighbour(-1, +1)
    for i, p in enumerate(parts):
        if isinstance(p, Straight):
            d = dirs[i]
            base = {"name": p.name, "piece": i, "power": value_at(p.heater_W),
                    "coils": p.coil["coils"] if p.coil else None}
            if p.plan_span is not None:                       # coiled HX: lead between the end blocks
                # The lead moves the length plan_span in the plan direction h.
                # n points from the lead toward the coil. Keep the coil data in boxes.
                h = np.array([d[0], d[1], 0.0]) / (np.hypot(d[0], d[1]) or 1.0)
                Q = P + p.plan_span * h + np.array([0, 0, p.length * np.sin(np.radians(p.incline))])
                c = p.coil or {}
                n = c.get("side", 1) * np.array([-h[1], h[0], 0.0])        # toward the coil
                boxes.append({"a": P.copy(), "b": Q.copy(), "h": h, "n": n, "R": c.get("R", 0.11),
                              "straight": c.get("straight", 0.165), "od": c.get("od", 0.032),
                              "coils": c.get("coils", 1)})
                polys.append({**base, "pts": np.array([P, Q]), "kind": "hx"})
                P = Q
            else:
                # Usual straight: move by its length in its direction.
                Q = P + p.length * d
                kind = "heater" if base["power"] > 0 else ("hx" if p.hx else "tube")
                polys.append({**base, "pts": np.array([P, Q]), "kind": kind})
                P = Q
            d_now = d
        elif isinstance(p, Bend):
            # Bend: find the directions before (d1) and after (d2) the bend.
            # th = the angle between them [rad].
            Rb = (loop.bend_R_in if p.R_in is None else p.R_in) * INCH
            d1, d2 = neighbour(i, -1), neighbour(i, +1)
            th = np.arccos(np.clip(np.dot(d1, d2), -1, 1))
            base = {"name": "bend", "piece": i, "power": 0.0, "coils": None, "kind": "tube"}
            # If th is 0, the two directions are the same. Move by the arc length in a straight line.
            if th < 1e-6:
                Q = P + Rb * np.radians(p.angle) * d1
                polys.append({**base, "pts": np.array([P, Q])})
                P = Q
            else:
                # Otherwise, make a true 3-D arc with the radius Rb in the plane of d1 and d2.
                # nv points from the start of the arc to its centre C.
                nv = d2 - np.dot(d1, d2) * d1
                nv /= np.linalg.norm(nv)
                C = P + Rb * nv
                ph = np.linspace(0, th, 24)
                pts = np.array([C - Rb * nv * np.cos(f) + Rb * d1 * np.sin(f) for f in ph])
                polys.append({**base, "pts": pts})
                P = pts[-1]
        # Point items: keep the position and the local tube direction.
        elif isinstance(p, Thermocouple):
            markers.append(("tc", P.copy(), p.name, d_now))
        elif isinstance(p, PressureTap):
            markers.append(("pt", P.copy(), p.name, d_now))
        elif isinstance(p, Fitting):
            markers.append(("fit", P.copy(), p.name or p.kind, d_now))
    return polys, markers, boxes


def draw_views(loop, save=None, which=("top", "front", "side"), title="LOOP DRAWING", font_size=18.0,
               width=11.0, pump_xy_in=(0.0, -4.5)):
    """Draw the true TOP, FRONT and RIGHT-SIDE views of the loop.

    Each view is a separate figure, in the draw_loop() style
    (grid, legend, tape heaters, TC bubbles, unions and tank).
    Each view is a true projection of the 3-D path (incline, back, heading and true bend arcs).
    Thus, a tube that goes into the page or out of the page shows as a point.
    The top view has the same x range and the same scale as the front view.

    Arguments:
        loop        The LoopLayout.
        save        A file name, for example "loop.png".
                    The function then saves loop_top.png, loop_front.png and loop_side.png.
        which       The views to draw. Default: all three.
        title       The title above each view.
        font_size   The font size.
        width       The width of each figure [inch].
        pump_xy_in  The (x, y) position of the pump column (the loop outlet) from the tank centre [inch].
                    x: + = to the right, along the loop. y: + = toward the back.
                    Default (0, -4.5). None = the tank centre is between the two tubes.

    The tank centre is always at x = 0 and y = 0 in each view.
    """
    # Step 1 - Make the 3-D path.
    polys, markers, boxes = _path3d(loop)
    # Step 2 - Find the tank centre. p0 = the pump outlet. p1 = the return outlet.
    p0, p1 = polys[0]["pts"][0], polys[-1]["pts"][-1]
    if pump_xy_in is not None:                                    # tank centre from the pump column position
        tc = p0 - np.array([pump_xy_in[0] * INCH, pump_xy_in[1] * INCH, 0.0])
    else:
        tc = 0.5 * (p0 + p1)                                      # tank centre (plan): between the two pipes
    # Step 3 - Move all the points. Then the tank centre is at x = 0 and y = 0.
    # put the tank centre at x = y = 0: every view is measured from the tank centre
    sh = np.array([tc[0], tc[1], 0.0])
    polys = [{**q, "pts": q["pts"] - sh} for q in polys]
    markers = [(kd, P - sh, nm, d) for kd, P, nm, d in markers]
    boxes = [{**b, "a": b["a"] - sh, "b": b["b"] - sh} for b in boxes]
    p0, p1, tc = p0 - sh, p1 - sh, tc - sh

    # Step 4 - Make the plan outline (racetrack) of each coiled HX,
    # and the start and end of its near straight.
    rings, ends = [], []                                          # HX racetrack outline and ends (plan)
    for b in boxes:
        a, bb, n, Rc, h = b["a"], b["b"], b["n"], b["R"], b["h"]
        cen = 0.5 * (a + bb) + n * (Rc + 0.5 * b["od"])
        L2 = 0.5 * b["straight"]
        ph = np.linspace(-np.pi / 2, np.pi / 2, 20)
        rings.append(np.array([cen + (L2 + Rc * np.cos(f)) * h + Rc * np.sin(f) * n for f in ph] +
                              [cen + (-L2 - Rc * np.cos(f)) * h - Rc * np.sin(f) * n for f in ph]))
        ends.append((cen - L2 * h - Rc * n, cen + L2 * h - Rc * n))  # where the coil's near straight starts / ends

    def project(i, j):
        """Project the 3-D path on two axes and give it in the format of draw_loop().

        (i, j) = (0, 1): top view. (0, 2): front view. (1, 2): side view.
        A coiled HX shows as a racetrack ring in the top view,
        and as a box in the front view and in the side view.
        """
        lines, k = [], 0
        for q in polys:
            L = {"xs": list(q["pts"][:, i]), "zs": list(q["pts"][:, j]), "kind": q["kind"], "name": q["name"],
                 "power": q["power"], "piece": q["piece"], "coils": q["coils"]}
            if q["kind"] == "hx" and q["coils"]:
                a, bb = q["pts"][0], q["pts"][-1]
                rg = rings[k]; k += 1
                if j == 1:                                        # top view
                    L["ring"] = rg[:, [0, 1]]
                    L["ring_ends"] = [e[[0, 1]] for e in ends[k - 1]]
                elif i == 0:                                      # front view: ports at the box ends
                    L["box"] = (a[0], bb[0], min(a[2], bb[2]), max(a[2], bb[2]))
                else:                                             # side view: both ports on the header side
                    far = rg[:, 1].max() if rg[:, 1].mean() > a[1] else rg[:, 1].min()
                    L["box"] = (a[1], far, min(a[2], bb[2]), max(a[2], bb[2]))
                    L["ports_side"] = True
            lines.append(L)
        mk = [(kd, P[i], P[j], nm) for kd, P, nm, _ in markers]
        return lines, mk, []

    # Step 5 - Find the plot ranges. All the views have the same scale.
    # The side view has the same span as the front view.
    x_all = np.concatenate([q["pts"][:, 0] for q in polys])
    xlim = (min(x_all.min(), 0) - 0.45, max(x_all.max(), 0) + 0.25)
    y_all = np.concatenate([q["pts"][:, 1] for q in polys] + [r[:, 1] for r in rings])
    tk = getattr(loop, "tank", None)
    rW = 0.5 * ((tk["frame_W"] or tk["plate_D"] or tk["D"]) if tk is not None else 0.2)
    y0 = min(y_all.min(), tc[1] - rW) - 0.3
    ylim_side = (y0, y0 + (xlim[1] - xlim[0]))                    # same span (scale) as the front view
    # one figure size for all three, tall enough that every plot uses the full width (same scale)
    z_all = np.concatenate([q["pts"][:, 2] for q in polys])
    z_span = (z_all.max() + 0.25) - (min(0.0, z_all.min()) - 0.2)
    fig_h = 0.87 * width * z_span / (xlim[1] - xlim[0]) / 0.85 * 1.03
    kw = dict(title=title, font_size=font_size, figsize=(width, fig_h))
    # name("top") gives "loop_top.png" if save="loop.png". If save is None, the result is None.
    name = lambda tag: (str(save).replace(".png", f"_{tag}.png") if save else None)

    # Step 6 - Draw each view that is in "which".
    if "top" in which:
        draw_loop(loop, path=project(0, 1), plan=True, tank_c=(tc[0], tc[1]), xlim=xlim, th_labels=False,
                  xlabel="X, ALONG THE LOOP [m]", ylabel="Y, TOWARD THE BACK [m]",
                  save=name("top"), **kw)
    if "front" in which:
        draw_loop(loop, path=project(0, 2), tank_xc=tc[0], xlim=xlim,
                  xlabel="X, ALONG THE LOOP [m]", save=name("front"), **kw)
    if "side" in which:
        draw_loop(loop, path=project(1, 2), tank_xc=tc[1], xlim=ylim_side, th_labels=False,
                  xlabel="Y, TOWARD THE BACK [m]", save=name("side"), **kw)