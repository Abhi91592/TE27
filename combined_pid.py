# combined_pid.py — sCO2 closed loop (CATER) + molten salt loop, joined at the salt-to-sCO2 HX
# Uses the symbols in pid_symbols.py. Run: python combined_pid.py
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import display

_src = open("pid_symbols.py").read()
_src = re.sub(r"FONT\s*[-+]\s*\d+", "FONT", _src).replace("self.fs + (1 if i == 0 else -1)", "self.fs")
exec(_src)
plt.rcParams["font.weight"] = "bold"
FONT = 19      # one text size for the whole sheet
LW = 4.5   # flow-line width

SCO2 = LINE_COLOR["CO2"]
SALT = (215, 110, 0, 255)
N2 = (0, 130, 90, 255)
ELEC = (60, 60, 60, 255)
BOUND = (0, 90, 255, 255)
GREY_T = (85, 85, 85, 255)
WATER = (0, 150, 200, 255)   # chilled water   # text of the sCO2 (CATER) loop


class Box(UnitOperation):
    # plain equipment box with centred label lines
    def __init__(self, id, position, size, lines, fill=WHITE):
        super().__init__(id, id, position=position, size=size)
        self.lines, self.fill = lines, fill

    def draw(self, ctx):
        x, y = self.position
        w, h = self.size
        ctx.rectangle([(x, y), (x + w, y + h)], self.fill, BLACK, 1.5)
        n = len(self.lines)
        for i, s in enumerate(self.lines):
            ctx.text((x + w / 2, y + h / 2 + 5 + (i - (n - 1) / 2) * 23), s, "Arial", BLACK,
                     fontSize=FONT)


class Recuperator(UnitOperation):
    # square with a diagonal (as in the CATER schematic)
    def draw(self, ctx):
        x, y = self.position
        w, h = self.size
        ctx.rectangle([(x, y), (x + w, y + h)], WHITE, BLACK, 1.5)
        ctx.line((x, y + h), (x + w, y), BLACK, 1.5)


class Cooler(UnitOperation):
    # finned cooler: rectangle with fins + fan bubble below
    def draw(self, ctx):
        x, y = self.position
        w, h = self.size
        ctx.rectangle([(x, y), (x + w, y + h)], WHITE, BLACK, 1.5)
        for k in range(1, 12):
            xx = x + w * k / 12
            ctx.line((xx, y), (xx, y + h), BLACK, 0.8)
        cx, cy = x + w / 2, y + h + 22
        ctx.line((cx - 36, cy - 9), (cx + 36, cy + 9), BLACK, 1.5)
        ctx.line((cx - 36, cy + 9), (cx + 36, cy - 9), BLACK, 1.5)
        ctx.circle([(cx - 4, cy - 4), (cx + 4, cy + 4)], BLACK, BLACK, 1)


class PumpSym(UnitOperation):
    # centrifugal pump: circle with discharge tangent, inlet from the right
    def draw(self, ctx):
        x, y = self.position
        w, h = self.size
        ctx.circle([(x, y), (x + w, y + h)], WHITE, BLACK, 1.5)
        ctx.path([(x + w * 0.2, y + h * 0.2), (x + w / 2, y + h), (x + w * 0.8, y + h * 0.2)], None, BLACK, 1.2)


class SaltTank(UnitOperation):
    # salt tank with cover-gas space, salt level and furnace heater underneath
    def draw(self, ctx):
        x, y = self.position
        w, h = self.size
        ctx.rectangle([(x, y + h * 0.3), (x + w, y + h)], (253, 230, 200, 255), None, 0)
        ctx.rectangle([(x, y), (x + w, y + h)], None, BLACK, 2)
        ctx.line((x - 10, y), (x + w + 10, y), BLACK, 4)                  # top plate
        ctx.path([(x + 10, y + h * 0.3), (x + w - 10, y + h * 0.3)], None, SALT, 1, dashArray="6,4")
        ctx.path([(x + w - 40, y + h * 0.3 - 9), (x + w - 32, y + h * 0.3), (x + w - 24, y + h * 0.3 - 9)],
                 WHITE, BLACK, 1, close=True)
        ctx.text((x + w / 2, y + h * 0.68), "Molten salt (HITEC)", "Arial", BLACK, fontSize=FONT)
        ctx.text((x + w / 2, y + h * 0.18), "N2 cover gas", "Arial", BLACK, fontSize=FONT)
        # furnace / heater
        hy = y + h + 14
        pts = [(x + 30, hy)]
        for k in range(12):
            pts.append((x + 30 + (w - 60) * (k + 0.5) / 12, hy + (7 if k % 2 == 0 else -7)))
        pts.append((x + w - 30, hy))
        ctx.path(pts, None, ELEC, 1.5)
        ctx.text((x + w / 2, hy + 34), "Furnace heater (bath)", "Arial", BLACK, fontSize=FONT)


class Motor(UnitOperation):
    # pump motor (M) with the VFD stacked above it and the shaft down into the tank
    def __init__(self, id, centre, shaft_to):
        super().__init__(id, id, position=(centre[0] - 24, centre[1] - 24), size=(48, 48))
        self.c, self.s = centre, shaft_to

    def draw(self, ctx):
        cx, cy = self.c
        ctx.line((cx, cy + 24), (cx, self.s), BLACK, 3)
        ctx.circle([(cx - 24, cy - 24), (cx + 24, cy + 24)], WHITE, BLACK, 1.5)
        ctx.text((cx, cy + 7), "M", "Arial", BLACK, fontSize=FONT)
        ctx.rectangle([(cx - 36, cy - 90), (cx + 36, cy - 48)], WHITE, BLACK, 1.5)
        ctx.text((cx, cy - 62), "VFD", "Arial", BLACK, fontSize=FONT)
        ctx.path([(cx, cy - 48), (cx, cy - 24)], None, ELEC, 1, dashArray="4,3")
        ctx.text((cx + 34, cy + 7), "Salt pump", "Arial", BLACK, fontSize=FONT, textAnchor="start")


class Cylinder(UnitOperation):
    def __init__(self, id, position, size, lines, top=False):
        super().__init__(id, id, position=position, size=size)
        self.lines, self.top = lines, top

    def draw(self, ctx):
        x, y = self.position
        w, h = self.size
        ctx.rectangle([(x, y + 8), (x + w, y + h)], WHITE, BLACK, 1.5)
        ctx.rectangle([(x + w * 0.3, y), (x + w * 0.7, y + 8)], WHITE, BLACK, 1.2)
        n = len(self.lines)
        for i, s in enumerate(self.lines):
            yy = (y - 12 - 22 * (n - 1 - i)) if self.top else (y + h + 24 + 22 * i)
            ctx.text((x + w / 2, yy), s, "Arial", BLACK, fontSize=FONT)


class Needle(UnitOperation):
    # needle valve: bow-tie with a small triangle on top
    def draw(self, ctx):
        x, y = self.position
        w, h = self.size
        ctx.path([(x, y), (x + w, y + h), (x + w, y), (x, y + h)], WHITE, BLACK, 1.5, close=True)
        ctx.path([(x + w * 0.3, y - 14), (x + w * 0.7, y - 14), (x + w / 2, y + h / 2)], WHITE, BLACK, 1.2, close=True)


class SmallTC(UnitOperation):
    # small surface / flow TC marker (as on the CATER test section)
    def __init__(self, id, centre, flow=False):
        super().__init__(id, id, position=(centre[0] - 7, centre[1] - 7), size=(14, 14))
        self.c, self.flow = centre, flow

    def draw(self, ctx):
        cx, cy = self.c
        ctx.circle([(cx - 7, cy - 7), (cx + 7, cy + 7)], BLACK if self.flow else WHITE, BLACK, 1)
        ctx.line((cx, cy + 7), (cx, cy + 15), BLACK, 1)




# ---------- sheet-level overrides: thicker flow lines, bigger legend and title block ----------
def _stream_draw(self, ctx):
    ctx.path(self._polyline(r=9), None, self.color, LW, False, "10,7" if self.dashed else None, self.arrow)
StreamPID.draw = _stream_draw


class LegendBig(UnitOperation):
    def __init__(self, position, items, w=266, row=42):
        super().__init__("legend", "legend", position=position, size=(w, row * (len(items) + 1)))
        self.items, self.w, self.row = items, w, row

    def draw(self, ctx):
        x, y = self.position
        ctx.rectangle([(x, y), (x + self.w, y + self.row * (len(self.items) + 1) + 6)], WHITE, BLACK, 1.5)
        ctx.text((x + 14, y + 30), "LINE LEGEND", "Arial", BLACK, fontSize=FONT, textAnchor="start")
        for i, (text, color, dashed, tcol) in enumerate(self.items):
            yy = y + self.row * (i + 1) + 18
            ctx.path([(x + 14, yy), (x + 84, yy)], None, color, LW + 1.5, False, "12,8" if dashed else None)
            ctx.text((x + 98, yy + 8), text, "Arial", tcol, fontSize=FONT, textAnchor="start")


class FrameBig(Frame):
    def draw(self, ctx):
        X0, Y0 = self.position
        W, H = self.size
        ctx.rectangle([(X0, Y0), (X0 + W, Y0 + H)], None, BLACK, 2.5)
        ctx.rectangle([(X0 + 10, Y0 + 10), (X0 + W - 10, Y0 + H - 10)], None, BLACK, 1.2)
        x, y, w, h = X0 + W - 540, Y0 + H - 120, 530, 110
        ctx.rectangle([(x, y), (x + w, y + h)], WHITE, BLACK, 1.5)
        ctx.line((x, y + 40), (x + w, y + 40), BLACK, 1)
        ctx.line((x, y + 72), (x + w, y + 72), BLACK, 1)
        ctx.line((x + w * 0.36, y + 72), (x + w * 0.36, y + h), BLACK, 1)
        ctx.line((x + w * 0.70, y + 72), (x + w * 0.70, y + h), BLACK, 1)
        ctx.text((x + w / 2, y + 29), self.t[0], "Arial", BLACK, fontSize=FONT)
        ctx.text((x + w / 2, y + 63), self.t[1], "Arial", BLACK, fontSize=FONT)
        ctx.text((x + 8, y + 98), f"DWG: {self.t[2]}", "Arial", BLACK, fontSize=FONT, textAnchor="start")
        ctx.text((x + w * 0.36 + 8, y + 98), f"REV {self.t[3]}  {self.t[4]}", "Arial", BLACK, fontSize=FONT, textAnchor="start")
        ctx.text((x + w * 0.70 + 8, y + 98), f"SHEET {self.t[5]}", "Arial", BLACK, fontSize=FONT, textAnchor="start")


def L(id, pos, lines, d=0, anchor="middle"):
    return Label(id, pos, lines, fontSize=FONT, anchor=anchor)


def valve(id, x, y, closed=False, vertical=False):
    if vertical:
        return ManualValvePID(id, (x - 13, y - 25), size=(26, 50), closed=closed, vertical=True)
    return ManualValvePID(id, (x - 25, y - 13), size=(50, 26), closed=closed)


def P(pts, color=None, arrow=True, dashed=False):
    return StreamPID("", pts[0], pts[1:-1], pts[-1], color or SCO2, (0, 0), dashed=dashed, arrow=arrow)


R = 30


def _inst_draw(self, ctx):
    # bubble with the function above the bar and the number well below it
    (cx, cy), (tx, ty), r = self.centre, self.tap, self.r
    d = max(((tx - cx) ** 2 + (ty - cy) ** 2) ** 0.5, 1)
    ctx.path([(cx + r * (tx - cx) / d, cy + r * (ty - cy) / d), self.tap], None, BLACK, 1, dashArray="4,3")
    ctx.circle([(cx - r, cy - r), (cx + r, cy + r)], WHITE, BLACK, 1.5)
    ctx.line((cx - r, cy), (cx + r, cy), BLACK, 0.8)
    ctx.text((cx, cy - 7), self.func, "Arial", BLACK, fontSize=FONT)
    ctx.text((cx, cy + 22), self.num, "Arial", BLACK, fontSize=FONT)
Instrument.draw = _inst_draw


class PDPump(UnitOperation):
    # positive-displacement pump (ISO 1219): circle with a filled triangle at the outlet edge
    def draw(self, ctx):
        x, y = self.position
        w, h = self.size
        r = w / 2
        cx, cy = x + r, y + h / 2
        ctx.circle([(x, y), (x + w, y + h)], WHITE, BLACK, 1.5)
        ctx.path([(cx + r - 14, cy - 9), (cx + r, cy), (cx + r - 14, cy + 9)], BLACK, BLACK, 1, close=True)


class WaterTank(UnitOperation):
    # simple water tank: rectangle, water fill below a level line
    def draw(self, ctx):
        x, y = self.position
        w, h = self.size
        lvl = y + 14
        ctx.rectangle([(x, lvl), (x + w, y + h)], (215, 235, 248, 255), None, 0)
        ctx.rectangle([(x, y), (x + w, y + h)], None, BLACK, 1.5)
        ctx.line((x, lvl), (x + w, lvl), WATER, 1.2)


class Accumulator(UnitOperation):
    # ISO 1219 gas-loaded accumulator: vertical capsule with a dividing line, port at the bottom
    def draw(self, ctx):
        x, y = self.position
        w, h = self.size
        r = w / 2
        cx = x + r
        pts = []
        for k in range(0, 19):                       # top semicircle
            a = np.pi + np.pi * k / 18
            pts.append((cx + r * np.cos(a), y + r + r * np.sin(a)))
        for k in range(0, 19):                       # bottom semicircle
            a = np.pi * k / 18
            pts.append((cx + r * np.cos(a), y + h - r + r * np.sin(a)))
        ctx.path(pts, WHITE, BLACK, 1.5, close=True)
        ctx.line((x, y + h / 2), (x + w, y + h / 2), BLACK, 1.2)


class DPInst(UnitOperation):
    # differential-pressure transmitter: one bubble, two dashed impulse lines (polylines to the taps)
    def __init__(self, id, centre, legs, func="DPT", num="1", r=30):
        super().__init__(id, id, position=(centre[0] - r, centre[1] - r), size=(2 * r, 2 * r))
        self.c, self.legs, self.func, self.num, self.r = centre, legs, func, num, r

    def draw(self, ctx):
        cx, cy = self.c
        r = self.r
        for leg in self.legs:
            ctx.path(leg, None, BLACK, 1, dashArray="4,3")
        ctx.circle([(cx - r, cy - r), (cx + r, cy + r)], WHITE, BLACK, 1.5)
        ctx.line((cx - r, cy), (cx + r, cy), BLACK, 0.8)
        ctx.text((cx, cy - 7), self.func, "Arial", BLACK, fontSize=FONT)
        ctx.text((cx, cy + 22), self.num, "Arial", BLACK, fontSize=FONT)
items, pipes = [], []

# ================= sCO2 loop =================
Y_TOP, Y_HXI, Y_HOT, Y_CL, Y_B = 110, 300, 485, 630, 760
Y_R = 860   # sCO2 return row (Coriolis / three-point joint)
zz = [(740, Y_TOP)] + [(750 + 11.25 * k, Y_TOP + (11 if k % 2 == 0 else -11)) for k in range(8)] + [(840, Y_TOP)]
items += [
    valve("V-4", 1250, 965, vertical=True),
    Cylinder("CYL", (850, 962), (44, 110), ["CO2 cylinder"]),
    PDPump("BP", "BP", position=(1085, 990), size=(54, 54)),
    L("lbl_bp", (1112, 1072), ["Booster pump"], -3),
    FlowMeterPID("CM", (1100, Y_R - 17), direction="left", size=(60, 34)),
    L("lbl_cm", (1130, 920), ["Coriolis", "flow meter"], -3),
    Instrument("FT-1", (1130, 800), (1130, Y_R - 17), r=R),
    Recuperator("RX", "RX", position=(970, 440), size=(90, 90)),
    L("lbl_rx", (995, 432), ["Recuperator"], anchor="end"),
    L("lbl_co", (900, 395), ["Cold out"], -3),
    L("lbl_jh", (790, 82), ["Joule heating"], -2),
    L("lbl_hi", (1120, 250), ["Hot in"], -3, "end"),
    L("lbl_ho", (1005, 568), ["Hot out"], -4, "end"),
    Cooler("CL", "CL", position=(1050, Y_CL - 20), size=(150, 40)),
    L("lbl_cl", (1125, Y_CL - 30), ["Air cooler"], -1),
    WaterTank("HT", "HT", position=(1230, Y_CL - 34), size=(140, 72)),
    L("lbl_ht", (1300, Y_CL + 66), ["Hydronic tank"], -3),
    Box("WC", (1225, 440), (150, 52), ["Water chiller"]),
    Instrument("TC-9", (1405, 572), (1405, Y_CL), r=R),     # before Sigma pump
    Instrument("PT-3", (1075, 320), (1130, 320), r=R),     # before recuperator hot in
    Instrument("RTD-1", (880, 548), (880, Y_HOT), r=R),     # recuperator cold in
    Instrument("RTD-2", (976, 343), (976, 405), r=R),       # recuperator cold out
    Instrument("RTD-3", (1075, 195), (1130, 195), r=R),     # recuperator hot in
    Instrument("RTD-4", (955, 610), (1015, 610), r=R),      # recuperator hot out
    DPInst("DPT-1", (1145, 485), [[(1115, 485), (1100, 485)],                        # cold-out tap
                                  [(1145, 515), (1145, 540), (940, 540), (940, 485)]]),  # cold-in tap
    Accumulator("BT", "BT", position=(1315, 885), size=(40, 65)),
    L("lbl_bt", (1365, 924), ["Buffer tank"], -3, "start"),
    PumpSym("RP", "RP", position=(1413, 718), size=(54, 54)),
    L("lbl_rp", (1404, 752), ["Sigma pump"], -3, "end"),
    Box("HB", (910, 75), (180, 70), ["Heater bank"], fill=(255, 240, 225, 255)),
    L("lbl_ci", (895, 475), ["Cold in"], -3),
]
pipes += [
    P([(1060, Y_HOT), (1100, Y_HOT), (1100, 405), (400, 405), (400, 350)]),                                # recuperator cold out -> HX-1
    P([(400, 250), (400, Y_TOP), (740, Y_TOP)], arrow=False),                     # HX-1 -> Joule heating
    P(zz, arrow=False),
    P([(840, Y_TOP), (910, Y_TOP)]),                                              # Joule heating -> heater bank
    P([(1090, Y_TOP), (1130, Y_TOP), (1130, 370), (1015, 370), (1015, 440)]),     # heater bank -> recuperator hot in (top)
    P([(894, 1017), (1085, 1017)], dashed=True),
    P([(1139, 1017), (1250, 1017), (1250, Y_R)], dashed=True),
    P([(1015, 530), (1015, Y_CL), (1050, Y_CL)]),                                 # recuperator hot out -> air cooler
    P([(1200, Y_CL), (1230, Y_CL)]),                                              # air cooler -> hydraulic tank
    P([(1370, Y_CL), (1440, Y_CL), (1440, 718)]),                                 # hydraulic tank -> Sigma pump
    P([(1440, 772), (1440, Y_R), (1160, Y_R)]),                                   # Sigma pump -> buffer tank
    P([(1335, Y_R), (1335, 885)], arrow=False),                                   # buffer tank (accumulator) branch
    P([(1270, Y_CL - 34), (1270, 492)], WATER),                                    # hydraulic tank -> water chiller
    P([(1330, 492), (1330, Y_CL - 34)], WATER),                                    # water chiller -> hydraulic tank                      # hydraulic tank <-> water chiller                                   # three-point (tee) connection
    P([(1100, Y_R), (820, Y_R), (820, Y_HOT), (970, Y_HOT)]),                     # Coriolis -> recuperator cold in
]

# ================= HX-1 =================
HXc, HXs = (400, 300), 100
items += [
    PFDHeatExchanger("HX", "HX", position=(HXc[0] - HXs / 2, HXc[1] - HXs / 2), size=(HXs, HXs)),
    L("lbl_hx", (462, 242), ["HX-1 salt-to-sCO2", "tube-in-tube"], anchor="start"),
    Instrument("TC-2", (300, 228), (300, Y_HXI), r=R),
    Instrument("TC-3", (530, 355), (530, 405), r=R),
    Instrument("PT-1", (600, 355), (600, 405), r=R),
    Instrument("TC-4", (480, 180), (400, 180), r=R),
    Instrument("PT-2", (580, 180), (580, Y_TOP), r=R),
    L("lbl_sin", (178, 525), ["Salt in"], anchor="end"),
    L("lbl_sout", (458, 510), ["Salt out"], anchor="end"),
]

# ================= molten salt loop =================
items += [
    SaltTank("TK", "TK", position=(100, 820), size=(360, 150)),
    Motor("M-1", (280, 745), 820),
    Instrument("TC-1", (95, 770), (190, 770), r=R),
    Instrument("TC-5", (320, 580), (470, 580), r=R),
    Instrument("TC-6", (535, 735), (470, 735), r=R),
    L("lbl_tc6", (95, 702), ["immersion", "probe"]),
    Instrument("TC-7", (50, 900), (100, 900), r=R),
    L("lbl_tc7", (50, 955), ["Bath TC"], -5),
    ReliefValve("PRV", (525, 902), [], up=True),
    ThreeWayValvePID("V-8", "V-8", position=(590, 878), role="diverting", open_port="A", size=(48, 48)),
    valve("V-9", 672, 845),
    Cylinder("N2C", (705, 795), (44, 110), ["Nitrogen", "cylinder"], top=True),
    Box("VAC", (660, 965), (130, 50), ["Vacuum"]),
]
pipes += [
    P([(190, 820), (190, Y_HXI), (350, Y_HXI)], SALT),
    P([(450, HXc[1]), (470, HXc[1]), (470, 770), (400, 770), (400, 820)], SALT),
    P([(460, 902), (590, 902)], N2, arrow=False),
    P([(614, 878), (614, 845), (705, 845)], N2, arrow=False),
    P([(614, 926), (614, 990), (660, 990)], N2, arrow=False),
]

legend = LegendBig((1222, 75), [("Molten salt", SALT, False, BLACK), ("Test section", BOUND, True, BLACK),
                                  ("N2 / vacuum", N2, False, BLACK), ("sCO2", SCO2, False, GREY_T),
                                  ("CO2 fill line", SCO2, True, GREY_T),
                                  ("Chilled water", WATER, False, GREY_T)])

add_line_hops(pipes)
class Boundary(UnitOperation):
    # dashed outline around the molten salt test section (drawn first, behind everything)
    def __init__(self, pts, label, label_pos):
        super().__init__("bound", "bound", position=pts[0], size=(1, 1))
        self.pts, self.label, self.lp = pts, label, label_pos

    def draw(self, ctx):
        ctx.path(self.pts + [self.pts[0]], None, BOUND, 5.0, False, "14,9")
        ctx.text(self.lp, self.label, "Arial", BOUND, fontSize=FONT + 8, textAnchor="start")


boundary = Boundary([(-8, 92), (672, 92), (672, 500), (545, 500), (545, 610), (805, 610), (805, 1045), (-8, 1045)],
                    "Molten salt test section", (6, 160))
def _inside(p, poly):
    # ray-casting point-in-polygon test
    x, y, c = p[0], p[1], False
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            c = not c
    return c


class SectionText:
    # wraps the drawing context: text inside the test section -> black, one size larger;
    # text outside (sCO2 / CATER loop) -> dark grey, same size
    def __init__(self, ctx, poly):
        self._c, self._poly = ctx, poly

    def __getattr__(self, name):
        return getattr(self._c, name)

    def text(self, position, text, fontFamily, textColor, fontSize=12, textAnchor="middle"):
        if _inside(position, self._poly):
            return self._c.text(position, text, fontFamily, BLACK, fontSize + 1, textAnchor)
        return self._c.text(position, text, fontFamily, GREY_T, fontSize, textAnchor)


ctx = ImageContext()
sctx = SectionText(ctx, boundary.pts)
boundary.draw(ctx)
for el in pipes + items:
    el.draw(sctx)
legend.draw(ctx)
ctx.render("combined_pid.png", scale=2, margin=20)
print("ok")
