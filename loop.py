"""
loop.py
=======
Loop pieces and loop engine for the UCF molten salt loop.

Pieces (describe the loop in flow order, starting at the pump discharge outlet):
    Straight(name, length, incline, back, heading)  straight tube (incline: +90 up, 0 flat, -90 down)
    HXCoil(name, coils, bend_R_in, straight_in, ...) coiled tube-in-tube HX (salt side), racetrack shape
    Bend(angle, R_in)                            tube bend (arc length and height added automatically)
    Fitting(kind)                                joint (names in correlations.JOINT_K)
    TapeHeater(name, start, end, power_W)        tape heater wrapped from piece `start` to piece `end`
                                                 (names of straights; bends between are covered too,
                                                 and so is a bend right after `end`)
    Thermocouple(name)                           immersion TC: probe loss + measurement point
    PressureTap(name)                            pressure tap: measurement point, no loss
    KLoss(name, K)                               anything else with a known K

Engine:
    LoopLayout(parts, pump, ...)                 builds the loop, tracks lengths and heights,
                                                 sums losses, finds flow / Hz / fill Hz
    my_loop.draw_views()                         true top, front and right-side views (drawing.py)
    my_loop.draw()                               unfolded side view (drawing.py)

Heights: 0 m = a fixed datum (in the notebook: the bottom of the tank frame, without the leveling
mounts). The return outlet (where the salt leaves the tube and falls into the tank) is at return_z;
the pump-outlet height is worked out from the geometry so the return outlet always lands there.
The tank salt surface is below the return outlet; the pump outlet is below the salt. Up is +.

Usage in the notebook (Cell 1):
    from loop import Straight, Bend, Fitting, Thermocouple, HXCoil, TapeHeater, LoopLayout
"""

from dataclasses import dataclass
from typing import Callable, Union

import warnings

import numpy as np
from scipy.optimize import brentq

from properties import HitecSalt, SS316L
from correlations import friction_factor, friction_factor_annulus, bend_K, fitting_K
from common import G, LPM, INCH, value_at

Number = Union[float, int]
TimeFn = Union[Number, Callable[[float], float]]


def tube_size(od_in, wall_in):
    """Inner diameter and wall thickness in metres from tube OD and wall (inches)."""
    if wall_in >= od_in / 2:
        raise ValueError("Wall thickness must be less than half the outer diameter")
    return (od_in - 2 * wall_in) * INCH, wall_in * INCH


# =============================================================
#  Segment: one tube piece as the solver sees it
# =============================================================
@dataclass
class Segment:
    """One tube section in flow order (built automatically from the pieces)."""
    name: str
    length: float                  # m
    dz: float                      # elevation gain along the flow, m (+ up, − down)
    D: float                       # inner diameter, m
    wall_t: float                  # wall thickness, m
    bends: tuple = ()              # ((R_over_D, angle), ...)
    fittings: tuple = ()           # joint names (correlations.JOINT_K)
    K_extra: float = 0.0           # any other constant K
    roughness: float = 1.5e-6      # m
    n_cells: int = 20
    wall: type = SS316L            # wall material
    power: TimeFn = 0.0            # heater power into the wall, W
    ins_t: float = 0.05            # insulation thickness, m  (k_ins, h_out and room T are solver inputs)
    hx: bool = False               # salt side of the heat exchanger
    coil: dict = None              # coiled HX: {"D_coil": m, "bend_fraction": -} (sCO2 curvature correction)

    def K_total(self, Re, rel_rough=None):
        """Total minor-loss coefficient of this section at Reynolds number Re.
        Bends: excess loss only (arc friction is in the segment friction). rel_rough: roughness / diameter
        of the passage (None = this tube)."""
        K = self.K_extra + 0.0 * np.asarray(Re, float)
        rr = self.roughness / self.D if rel_rough is None else rel_rough
        for rd, ang in self.bends:
            K = K + bend_K(Re, rd, ang, rel_rough=rr)
        for f in self.fittings:
            K = K + fitting_K(f, Re, self.D)
        return K


# =============================================================
#  Pieces (what you write in the notebook)
# =============================================================
@dataclass
class Straight:
    """Straight tube. incline: degrees from horizontal (+90 up, 0 flat, -90 down)."""
    name: str
    length: float                 # m
    incline: float = 0.0          # degrees
    heater_W: TimeFn = 0.0        # heater power on this piece, W (0 = unheated)
    ins_t: float = 0.05           # insulation thickness, m
    hx: bool = False              # True = salt side of the sCO2 heat exchanger
    back: bool = False            # True = this piece runs back toward the start (side view)
    hx_bends: tuple = ()          # bends inside the piece: ((R/D_h, angle), ...)   (HXCoil)
    plan_span: float = None       # drawing: horizontal distance covered in the side view (HXCoil)
    coil: dict = None             # coil data for the HX model (HXCoil)
    heading: float = None         # plan direction [deg] for the top / side views: 0 = the way the loop runs
                                  # in the side view, 90 = toward the back, 180 = back toward the start,
                                  # -90 = toward the front.  None = 0, or 180 if back=True


def _direction(incline, back=False):
    """Direction of a piece in the side view, degrees: 0 = forward, 90 = up, ±180 = backward."""
    return (180.0 - incline) if back else float(incline)


def _dir3(p):
    """True 3-D unit direction of a straight: x = along the side view, y = into the page, z = up."""
    head = p.heading if p.heading is not None else (180.0 if p.back else 0.0)
    i, h = np.radians(p.incline), np.radians(head)
    return np.array([np.cos(i) * np.cos(h), np.cos(i) * np.sin(h), np.sin(i)])


def _bend3(d1, d2, R, angle_deg):
    """True 3-D turn [deg] between directions d1 and d2, and the height change [m] of an arc of radius R
    from d1 to d2:  Δ = R·tan(θ/2)·(d1 + d2).  No turn: straight run of the bend's arc length along d1."""
    th = float(np.arccos(np.clip(d1 @ d2, -1.0, 1.0)))
    if th < 1e-6:
        return 0.0, R * np.radians(angle_deg) * d1[2]
    return np.degrees(th), R * np.tan(th / 2) * (d1[2] + d2[2])


def _turn(phi1, phi2):
    """Signed turn from direction phi1 to phi2, degrees, in (-180, 180]."""
    d = (phi2 - phi1 + 180.0) % 360.0 - 180.0
    return 180.0 if d == -180.0 else d


def HXCoil(name, coils=2, bend_R_in=4.50, straight_in=6.50, length_m=None, lead_m=0.0, drop_in=0.0,
           annulus_dh_in=0.62, plan_span_in=None, back=False, ins_t=0.05, heading=None,
           coil_side="left", outer_od_in=1.25):
    """Coiled tube-in-tube HX lying flat (coil axis vertical), racetrack shape.
    coils         : number of turns
    bend_R_in     : centreline radius of the 180° ends [inch]
    straight_in   : straight side of the racetrack, between the bends [inch]
    length_m      : heated (tube-in-tube) length [m]; None = coils x turn + lead_m
    lead_m        : straight lead between the end fittings [m] (used only if length_m is None)
    drop_in       : salt inlet fitting height minus salt outlet fitting height [inch] (+ = salt flows down)
    annulus_dh_in : hydraulic diameter of the salt annulus [inch] (1.25"x0.065" over 0.5" -> 0.62")
    plan_span_in  : port-to-port distance drawn in the side view [inch]; None = straight + 2 R
    heading       : plan direction of the lead between the two end blocks [deg] (top / side views)
    coil_side     : "left" or "right" of the lead (looking along the salt flow) where the coil lies
                    (drawing only; "right" with heading=0 = toward the front, inside the loop)
    Salt-side losses: 2 x coils 180° bends at R/D_h.  sCO2 side: curvature correction in the HX model."""
    R = bend_R_in * INCH
    turn = 2 * straight_in * INCH + 2 * np.pi * R
    L = float(length_m) if length_m is not None else coils * turn + lead_m
    n_b = 2 * int(coils)
    drop = drop_in * INCH
    incline = -np.degrees(np.arcsin(np.clip(drop / L, -1, 1)))
    span = (plan_span_in if plan_span_in is not None else straight_in + 2 * bend_R_in) * INCH
    return Straight(name, L, incline, hx=True, back=back, ins_t=ins_t, heading=heading,
                    hx_bends=tuple((bend_R_in / annulus_dh_in, 180.0) for _ in range(n_b)),
                    plan_span=span,
                    coil={"D_coil": 2 * R, "bend_fraction": min(1.0, n_b * np.pi * R / L), "coils": coils,
                          "bends": n_b, "R": R, "turn": turn, "straight": straight_in * INCH,
                          "side": 1 if coil_side == "left" else -1, "od": outer_od_in * INCH})


@dataclass
class TapeHeater:
    """Tape heater wrapped on the tube from piece `start` to piece `end` (piece names, in flow
    order; every piece in between, bends included, is covered). power_W is spread evenly
    over the covered length. power_W can be a number or a function of time."""
    name: str
    start: str
    end: str
    power_W: TimeFn = 0.0


@dataclass
class Bend:
    """Tube bend. Arc length and loss come from `angle`; the height change comes from the
    inclines of the straights before and after it.
    sideways=True: the bend also turns in plan view (3D), so its angle can be larger than the
    change in slope seen in the side view. This only silences the mismatch warning."""
    angle: float = 90.0           # degrees turned (true bend angle)
    R_in: float = None            # centreline radius, inches (None = loop default)
    name: str = "bend"
    sideways: bool = False        # True = bend also turns sideways (3D)


@dataclass
class Fitting:
    """Joint. Names in correlations.JOINT_K.  length_in: body length along the tube [inch];
    None = use LoopLayout(union_len_in=...) for compression unions, 0 for anything else."""
    kind: str                     # e.g. "compression_union"
    name: str = ""
    length_in: float = None


def expand_unions(parts, union_len_in=0.0):
    """Give each joint its body length: half a straight before it and half after it, in the
    direction of the tube it sits on (the straight before it, or after it if that is the HX).
    The joint loss stays on the joint. Returns a new list; the input list is not changed."""
    out, k = [], 0
    for i, p in enumerate(parts):
        if isinstance(p, Fitting):
            L_in = p.length_in if p.length_in is not None else (
                union_len_in if p.kind == "compression_union" else 0.0)
            if L_in and L_in > 0:
                prv = [q for q in parts[:i] if isinstance(q, Straight)]
                nxt = [q for q in parts[i + 1:] if isinstance(q, Straight)]
                ref = prv[-1] if prv and prv[-1].coil is None and not prv[-1].hx else (nxt[0] if nxt else prv[-1])
                k += 1
                mk = lambda tag: Straight(f"union_{k}{tag}", 0.5 * L_in * INCH, ref.incline,
                                          ins_t=ref.ins_t, back=ref.back, heading=ref.heading)
                out += [mk("a"), p, mk("b")]
                continue
        out.append(p)
    return out


@dataclass
class Thermocouple:
    """Immersion thermocouple sticking into the flow. Also marks a measurement point.
    Loss = drag of the probe (Cd ≈ 1.2 for a cylinder, Incropera Fig. 7.9, p. 456) + the fitting it is mounted in."""
    name: str
    probe_d_in: float = 0.125     # sheath diameter, inches (1/8")
    insertion_in: float = None    # how far it sticks into the bore, inches (None = to the centreline, D/2: as installed)
    mount: str = None             # fitting it sits in (None = welded boss, or a JOINT_K name)


@dataclass
class PressureTap:
    """Pressure gauge / transducer tap. No loss; marks a measurement point."""
    name: str


@dataclass
class KLoss:
    """Any other loss with a known K (flow meter, strainer, reducer...). K referenced to the tube velocity."""
    name: str
    K: float


# =============================================================
#  Loop engine
# =============================================================
class LoopLayout:
    """Pump-in-tank loop built from a list of pieces in flow order."""

    def __init__(self, parts, pump, tube_od_in, tube_wall_in, roughness=1.5e-6, cell_m=0.05,
                 salt_gap=0.05, return_type="full", tank_salt_volume=None,
                 salt=HitecSalt, bend_R_in=4.5, tape_heaters=None,
                 tank_id_in=None, tank_depth_in=None, salt_mass_kg=None, tank_top_z=None, salt_T=300.0,
                 tank_dish_depth_in=0.0, salt_level_below_top_in=None, adjust_piece=None, start_z=None,
                 return_z=0.0, tank_lid_z=None, tank_plate_od_in=None, tank_frame_w_in=None,
                 datum_label="RETURN OUTLET", union_len_in=0.0):
        """return_type: "full"      = tube runs full to the outlet (siphon), pump lifts to the return outlet
                     "free_fall" = down leg partly empty, pump lifts to the highest point (conservative)
        Tank (preferred): tank_id_in, tank_depth_in [inch, top plate to the bottom of the dish],
            tank_dish_depth_in [inch, dished bottom, modelled as a half-ellipsoid; 0 = flat],
            salt_mass_kg, tank_top_z [m, top of the salt well (top of tank_depth_in) above the datum], salt_T [°C].
            tank_lid_z [m, top of the top plate], tank_plate_od_in, tank_frame_w_in: drawing only.
            salt_level_below_top_in [inch]: MEASURED salt surface below the top (loop running); if given it
            sets the level, and the salt mass it implies is reported next to salt_mass_kg.
        adjust_piece, start_z: the length of the straight piece named adjust_piece is set so that the loop
            starts (pump outlet) at height start_z [m]. Use it to close the loop on fixed geometry, e.g. a
            riser that takes up a change in the HX height while the return line stays fixed. The salt level is calculated from the salt mass,
            the salt density at salt_T and the salt held up in the (full) loop.
        return_z: height of the return outlet above the datum [m] (0 = the return outlet is the datum).
        datum_label: what 0 m is, for the drawing axis (e.g. "TANK BASE").
        union_len_in: body length of every compression union [inch]; added as tube, half on each side.
        Without a tank: salt_gap = return outlet height above the salt surface [m] (old input).        cell_m: length of the loop cells [m] (mesh size of the thermal model; default 0.05 = 5 cm).
        """
        if return_type not in ("full", "free_fall"):
            raise ValueError('return_type must be "full" or "free_fall"')
        self.tank = None
        if tank_id_in is not None:
            if None in (tank_depth_in, salt_mass_kg, tank_top_z):
                raise ValueError("Tank needs tank_id_in, tank_depth_in, salt_mass_kg and tank_top_z")
            self.tank = {"D": tank_id_in * INCH, "H": tank_depth_in * INCH, "h_dish": tank_dish_depth_in * INCH,
                         "m": float(salt_mass_kg), "z_top": float(tank_top_z), "T": float(salt_T),
                         "meas": None if salt_level_below_top_in is None else salt_level_below_top_in * INCH,
                         "z_lid": float(tank_lid_z) if tank_lid_z is not None else float(tank_top_z),
                         "plate_D": None if tank_plate_od_in is None else tank_plate_od_in * INCH,
                         "frame_W": None if tank_frame_w_in is None else tank_frame_w_in * INCH}
        elif salt_gap < 0:
            raise ValueError("salt_gap must be >= 0: the return outlet is above the salt surface")
        import copy
        self.union_len_in = float(union_len_in)
        self.parts = [copy.copy(p) for p in expand_unions(parts, self.union_len_in)]   # own copies
        self.pump = pump
        self.hx_model = None           # HX model (hx.py) for the HX salt passage in section_losses / system_head
        self.D, self.wall_t = tube_size(tube_od_in, tube_wall_in)
        self.roughness = roughness
        self.cell_m = float(cell_m)                           # loop cell length [m] (mesh size)
        self.return_z = float(return_z)     # return outlet height above the datum [m]
        self.datum_label = datum_label
        self.z0 = 0.0                       # set by rebuild() so the return outlet is at return_z
        self.z_salt = self.return_z - float(salt_gap)      # tank salt surface height [m]
        self.return_type = return_type
        self.tank_salt_volume = tank_salt_volume
        self.salt = salt
        self.bend_R_in = bend_R_in
        self.tape_heaters = list(tape_heaters or [])
        self.adjust_piece, self.start_z, self.adjust_dL = adjust_piece, start_z, 0.0
        if adjust_piece is not None and start_z is not None:
            idx = [i for i, p in enumerate(self.parts) if isinstance(p, Straight) and p.name == adjust_piece]
            if not idx:
                raise ValueError(f"adjust_piece '{adjust_piece}' is not the name of a straight piece")
            p = self.parts[idx[0]]
            s_ = np.sin(np.radians(p.incline))
            if abs(s_) < 1e-6:
                raise ValueError(f"adjust_piece '{adjust_piece}' is horizontal: it cannot change the heights")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.rebuild()
            dL = (self.z0 - float(start_z)) / s_
            if p.length + dL <= 0:
                raise ValueError(f"'{adjust_piece}' would need a negative length ({p.length + dL:.3f} m): "
                                 f"check start_z or the other heights")
            p.length += dL
            self.adjust_dL = dL
        self.rebuild()

    # ---- build segments from pieces ----
    def rebuild(self):
        """Turn the list of pieces into tube segments. Call again after editing self.parts."""
        D, A = self.D, np.pi * self.D ** 2 / 4
        seg_piece = []                      # piece index of each segment
        self.z0 = 0.0                       # build from 0, then shift so the return outlet is at return_z
        self.segments, self.rows, self.points = [], [], []
        pending_fit, pending_K = [], 0.0          # losses listed before the first tube piece / right after the HX
        x = 0.0
        bend_mismatch = []

        def z_now():
            return self.z0 + sum(s.dz for s in self.segments)

        def attach(fit=None, K=0.0):
            """Loss of a point item (union, TC probe, K) goes on the tube piece before it. Right after the
            HX it goes on the tube piece AFTER it instead, so it uses the tube velocity, not the annulus."""
            nonlocal pending_K
            if self.segments and not self.segments[-1].hx:
                s = self.segments[-1]
                if fit:
                    s.fittings = s.fittings + (fit,)
                s.K_extra += K
            else:
                if fit:
                    pending_fit.append(fit)
                pending_K += K

        for i, p in enumerate(self.parts):
            # ---- pieces with length ----
            if isinstance(p, Straight):
                if not -90 <= p.incline <= 90:
                    raise ValueError(f"'{p.name}': incline {p.incline}° must be between -90 (down) and +90 (up); "
                                     f"use back=True for a piece running back toward the start")
                dz = p.length * np.sin(np.radians(p.incline))
                seg = Segment(p.name, p.length, dz, D, self.wall_t, roughness=self.roughness,
                              n_cells=max(2, int(round(p.length / self.cell_m))),
                              power=p.heater_W, ins_t=p.ins_t, hx=p.hx,
                              bends=tuple(p.hx_bends), coil=p.coil)
                kind = "heater" if value_at(p.heater_W, 0) > 0 else ("HX" if p.hx else "straight")
                K_row = None
            elif isinstance(p, Bend):
                R = (self.bend_R_in if p.R_in is None else p.R_in) * INCH
                L = R * np.radians(p.angle)
                # true 3-D directions of the straights on each side (incline, back, heading)
                prv = [q for q in self.parts[:i] if isinstance(q, Straight)]
                nxt = [q for q in self.parts[i + 1:] if isinstance(q, Straight)]
                d1 = _dir3(prv[-1]) if prv else np.array([0.0, 0.0, 1.0])
                d2 = _dir3(nxt[0]) if nxt else d1
                th3, dz = _bend3(d1, d2, R, p.angle)
                if abs(th3 - p.angle) > 0.5:
                    bend_mismatch.append(f"piece {i}: Bend({p.angle:g}) but the pieces around it turn {th3:.1f}° (3-D)")
                seg = Segment(f"{p.name} {p.angle:.0f}°", L, dz, D, self.wall_t, roughness=self.roughness,
                              bends=((R / D, p.angle),), n_cells=max(1, int(round(L / self.cell_m))))
                kind = "bend"
                K_row = (lambda Re, rd=R / D, ang=p.angle, rr=self.roughness / D: float(bend_K(Re, rd, ang, rel_rough=rr)))

            # ---- point items (no length): loss goes on the piece just before them ----
            else:
                if isinstance(p, Fitting):
                    attach(fit=p.kind)
                    label, kind = p.name or p.kind, "fitting"
                    K_show = (lambda Re, k=p.kind: float(fitting_K(k, Re, D)))
                elif isinstance(p, Thermocouple):
                    d = p.probe_d_in * INCH
                    Lp = (D / 2) if p.insertion_in is None else p.insertion_in * INCH
                    K_probe = 1.2 * d * min(Lp, D) / A
                    attach(fit=p.mount, K=K_probe)
                    label, kind = p.name, "TC"
                    K_show = (lambda Re, kp=K_probe, m=p.mount:
                              kp + (float(fitting_K(m, Re, D)) if m else 0.0))
                    self.points.append({"name": p.name, "type": "thermocouple", "x m": x,
                                        "z m": z_now(), "segment": len(self.segments) - 1})
                elif isinstance(p, PressureTap):
                    label, kind, K_show = p.name, "P tap", 0.0
                    self.points.append({"name": p.name, "type": "pressure", "x m": x,
                                        "z m": z_now(), "segment": len(self.segments) - 1})
                elif isinstance(p, KLoss):
                    attach(K=p.K)
                    label, kind, K_show = p.name, "K loss", p.K
                else:
                    raise TypeError(f"Unknown piece: {p}")
                self.rows.append({"#": i, "piece": kind, "name": label, "length m": 0.0,
                                  "incline °": np.nan, "x m": x, "z m": z_now(), "K": K_show})
                continue

            if pending_fit or pending_K:
                seg.fittings = seg.fittings + tuple(pending_fit)
                seg.K_extra += pending_K
                pending_fit, pending_K = [], 0.0
            self.segments.append(seg)
            seg_piece.append(i)
            x += seg.length
            self.rows.append({"#": i, "piece": kind, "name": seg.name, "length m": seg.length,
                              "incline °": p.incline if isinstance(p, Straight) else np.nan,
                              "x m": x, "z m": z_now(), "K": K_row})
        # tape heaters: spread each one's power over the segments it covers
        self.tape_spans = []
        names = [getattr(p, "name", None) if isinstance(p, Straight) else None for p in self.parts]
        for th in self.tape_heaters:
            try:
                i0, i1 = names.index(th.start), names.index(th.end)
            except ValueError:
                raise ValueError(f"TapeHeater '{th.name}': start '{th.start}' or end '{th.end}' "
                                 f"is not the name of a straight piece in the loop")
            if i1 < i0:
                raise ValueError(f"TapeHeater '{th.name}': end '{th.end}' comes before start '{th.start}'")
            # the wrap continues through any bend right after the end piece, so the next
            # heater (starting at the straight after that bend) picks up where this one stops
            while i1 + 1 < len(self.parts) and isinstance(self.parts[i1 + 1], Bend):
                i1 += 1
            covered = [k for k, ip in enumerate(seg_piece) if i0 <= ip <= i1
                       and not str(getattr(self.parts[ip], "name", "")).startswith("union_")]   # no tape on unions
            L_th = sum(self.segments[k].length for k in covered)
            for k in covered:
                s = self.segments[k]
                share = s.length / L_th
                old, P = s.power, th.power_W
                if callable(old) or callable(P):
                    s.power = (lambda t, o=old, p=P, f=share: value_at(o, t) + f * value_at(p, t))
                else:
                    s.power = float(old) + share * float(P)
            self.tape_spans.append((th, i0, i1, L_th))

        # shift all heights so the return outlet is at return_z
        shift = self.return_z - sum(s.dz for s in self.segments)
        self.z0 = shift
        for r in self.rows:
            r["z m"] += shift
        for pt in self.points:
            pt["z m"] += shift
        if self.tank is not None:
            self._tank_level()
        if self.z0 > self.z_salt:
            warnings.warn(f"Pump outlet ({self.z0:+.3f} m) is above the salt surface ({self.z_salt:+.3f} m). "
                          f"The pump must be submerged: check the in-tank pipe lengths in Cell 3, the tank top "
                          f"height or the salt mass.", stacklevel=2)
        if bend_mismatch:
            warnings.warn("Bend angle does not match the true 3-D turn between the straights next to it "
                          "(from their incline, back and heading). The bend angle sets its length and loss; the "
                          "straights set the heights. Fix one of them:\n  "
                          + "\n  ".join(bend_mismatch), stacklevel=2)
        return self

    # ---- geometry ----
    def heights(self):
        """Height at the end of each segment [m] above the datum (0 m)."""
        return self.z0 + np.cumsum([s.dz for s in self.segments])

    @property
    def z_return(self):
        return self.heights()[-1]

    @property
    def z_max(self):
        return max(self.z0, self.heights().max())

    @property
    def length(self):
        return sum(s.length for s in self.segments)

    # ---- tank ----
    def loop_volume(self):
        """Salt held in the loop tubes when full [m³] (tube bore; the HX annulus adds ≈ 0.06 L)."""
        return sum(s.length * np.pi * s.D ** 2 / 4 for s in self.segments)

    def tank_volume_below(self, z):
        """Tank volume [m³] below height z [m] measured up from the bottom of the dish
        (half-ellipsoid dish of depth h_dish, then a straight cylinder)."""
        t = self.tank
        R, h, H = t["D"] / 2, t["h_dish"], t["H"]
        A = np.pi * R ** 2
        z = min(max(z, 0.0), H)
        if h <= 0:
            return A * z
        if z <= h:
            return A * (z ** 2 / h - z ** 3 / (3 * h ** 2))
        return A * (2 * h / 3) + A * (z - h)

    def tank_level(self, V):
        """Salt height [m] above the bottom of the dish for a salt volume V [m³] in the tank."""
        from scipy.optimize import brentq as _bq
        if V <= 0:
            return 0.0
        return _bq(lambda z: self.tank_volume_below(z) - V, 0.0, self.tank["H"] * 1.5) \
            if V <= self.tank_volume_below(self.tank["H"]) else self.tank["H"]

    def _tank_level(self):
        """Salt level in the tank from the salt mass, density at the tank temperature and loop holdup."""
        t = self.tank
        A = np.pi * t["D"] ** 2 / 4
        rho = float(self.salt.rho(t["T"]))
        V_salt = t["m"] / rho
        V_loop = self.loop_volume()
        V_tank = self.tank_volume_below(t["H"])
        t.update(A=A, V=V_tank, V_dish=self.tank_volume_below(t["h_dish"]), rho=rho, V_salt=V_salt,
                 V_loop=V_loop, m_loop=V_loop * rho, z_bottom=t["z_top"] - t["H"])
        t.update(level_drained=self.tank_level(V_salt), level_running=self.tank_level(V_salt - V_loop))
        if t["meas"] is not None:                                   # measured level overrides the mass
            lvl = t["H"] - t["meas"]
            V_in_tank = self.tank_volume_below(lvl)
            t.update(level_mass=t["level_running"], level_running=lvl,
                     m_implied=(V_in_tank + V_loop) * rho, V_in_tank=V_in_tank)
            V_salt = V_in_tank + V_loop
        if V_salt > t["V"]:
            warnings.warn(f"{t['m']:.1f} kg of salt ({V_salt*1e3:.1f} L) does not fit in the tank "
                          f"({t['V']*1e3:.1f} L).", stacklevel=3)
        if V_salt - V_loop <= 0:
            raise ValueError("Not enough salt to fill the loop.")
        self.z_salt = t["z_bottom"] + t["level_running"]
        self.tank_salt_volume = V_salt - V_loop                 # salt in the tank while running [m³]
        if self.z_salt > self.return_z:
            warnings.warn(f"Salt surface ({self.z_salt:+.3f} m) is above the return outlet: the return is "
                          f"submerged. Check the tank top height.", stacklevel=3)

    @property
    def salt_gap(self):
        return self.return_z - self.z_salt

    def static_head(self):
        """Height the pump must hold up while running [m], measured from the tank salt surface.
        full     : up to the return outlet (= salt_gap); the down leg balances the up leg (siphon)
        free_fall: up to the highest point (down leg partly empty; conservative)"""
        top = self.z_return if self.return_type == "full" else self.z_max
        return top - self.z_salt

    # ---- hydraulics (single salt temperature) ----
    def section_losses(self, Q, T=300.0):
        """Head loss [m] of each segment at flow Q [m³/s], salt temperature T [°C].
        HX segments use the salt passage of the HX model (annulus area, D_h and annulus friction factor),
        as the solver does, when an HX model is attached: my_loop.hx_model = HX. Without it they are
        treated as loop tube."""
        rho, mu = float(self.salt.rho(T)), float(self.salt.mu(T))
        hx = getattr(self, "hx_model", None)
        out = []
        for s in self.segments:
            D, A, rough, a = s.D, np.pi * s.D ** 2 / 4, s.roughness, None
            if s.hx and hx is not None:
                if hasattr(hx, "salt_flow"):
                    D, A, rough = hx.salt_flow()
                if hasattr(hx, "salt_annulus_ratio"):
                    a = hx.salt_annulus_ratio()
            v = Q / A
            Re = rho * abs(v) * D / mu
            f = (friction_factor_annulus(Re, a, rough / D) if a is not None
                 else friction_factor(Re, rough / D))
            out.append((f * s.length / D + s.K_total(Re, rel_rough=rough / D)) * v * abs(v) / (2 * G))
        return np.array(out, dtype=float)

    def system_head(self, Q, T=300.0):
        """Head the pump must supply at flow Q: static + friction/fittings + exit loss into the tank."""
        v_exit = Q / (np.pi * self.segments[-1].D ** 2 / 4)
        return self.static_head() + self.section_losses(Q, T).sum() + v_exit * abs(v_exit) / (2 * G)

    def flow_at_hz(self, hz, T=300.0):
        """Operating flow [m³/s] at VFD frequency hz, or None (see describe_flow for why)."""
        N = float(self.pump.hz_to_rpm(hz))
        Q_hi = self.pump.Q_end(N=N)
        g = lambda Q: self.pump.head(Q, N) - self.system_head(Q, T)
        if g(1e-9) <= 0 or g(Q_hi) > 0:
            return None
        return brentq(g, 1e-9, Q_hi)

    def describe_flow(self, hz, T=300.0):
        """Flow at hz in words, explaining why if there is no answer."""
        N = float(self.pump.hz_to_rpm(hz))
        Q_hi = self.pump.Q_end(N=N)
        if self.pump.head(0.0, N) <= self.system_head(1e-9, T):
            return "no flow: pump cannot lift the salt high enough"
        if self.pump.head(Q_hi, N) > self.system_head(Q_hi, T):
            return (f"more than {Q_hi/LPM:.1f} L/min, past the end of the pump curve "
                    f"(loop resistance too low)")
        q = self.flow_at_hz(hz, T)
        note = "  (only once the loop is full; too low to fill)" if hz < self.fill_hz() else ""
        return f"{q/LPM:.1f} L/min, {q*float(self.salt.rho(T)):.3f} kg/s{note}"

    def hz_for_flow(self, Q_target, T=300.0):
        """VFD frequency for flow Q_target [m³/s]."""
        H_need = self.system_head(Q_target, T)
        g = lambda N: self.pump.head(Q_target, N) - H_need
        N_max = float(self.pump.hz_to_rpm(self.pump.max_hz))
        if g(N_max) < 0:
            raise ValueError(f"{Q_target/LPM:.1f} L/min needs more than {self.pump.max_hz} Hz")
        return float(self.pump.rpm_to_hz(brentq(g, 1.0, N_max)))

    def fill_hz(self):
        """Minimum VFD frequency to push salt from the tank surface to the highest point."""
        return self.pump.hz_for_shutoff_head(self.z_max - self.z_salt)

    # ---- drawing ----
    def draw(self, **kw):
        """Side view of the loop (see draw_loop for options, e.g. save="loop.png")."""
        from drawing import draw_loop
        draw_loop(self, **kw)

    def draw_views(self, **kw):
        """Top, front and right-side views (third-angle), from the piece headings (see draw_views)."""
        from drawing import draw_views
        draw_views(self, **kw)

    # ---- summary ----