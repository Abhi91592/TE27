"""
correlations.py
===============
Every pressure-loss and heat-transfer formula of the 1-D model, grouped by type, with its source.

    PART A  PRESSURE (hydraulics)
        A1  Pipe friction ............... friction_factor()      Darcy / Moody / Churchill (Darby & Chhabra)
        A2  Bends ....................... bend_K()               Idelchik, Section VI
        A3  Joints ...................... fitting_K()            compression union
        (Darcy ΔP, minor-loss ΔP and exit loss are APPLIED in steady_state_solver.py: _loop_dp, and hx.py: _pressure)

    PART B  HEAT TRANSFER
        B1  Convection, tube ............ nusselt()              VDI G1
        B2  Convection, annulus ......... nusselt_annulus_inner() VDI G2
        B2b Convection, coiled tube ..... nusselt_coil()         VDI G3
        B3  Conduction, tube wall ....... wall_conduction_UA()   cylindrical shell
        B4  Salt film + wall in series .. salt_wall_hA()
        B5  Heat loss to the room ....... insulation_U()         insulation + outside air

    PART C  CHECK TABLES ................ correlation_check()

Status labels used in the comments
    [CRANE]     taken as is from Crane TP-410
    [CRANE*]    from Crane, modified (the change is described next to it)
    [INCROPERA] taken as is from Incropera (Bergman et al.), 7th ed.
    [VDI]       taken as is from the VDI Heat Atlas, 2nd ed.
    [DARBY]     taken as is from Darby & Chhabra, Chemical Engineering Fluid Mechanics, 3rd ed.
    [IDELCHIK]  taken as is from Idel'chik, Handbook of Hydraulic Resistance (1966 transl.)
    [ASSUMED]   modelling choice, no published source

Crane equation and page numbers refer to:
    Crane Co., "Flow of Fluids Through Valves, Fittings, and Pipe," Technical Paper No. 410 (TP-410),
    metric edition. Page numbers are Crane's printed numbers.
Incropera equation and page numbers refer to:
    T. L. Bergman, A. S. Lavine, F. P. Incropera, D. P. DeWitt, Fundamentals of Heat and Mass Transfer,
    7th ed., Wiley, 2011. Page numbers are the printed numbers.
VDI equation and page numbers refer to:
    VDI e. V. (ed.), VDI Heat Atlas, 2nd ed., Springer, 2010 (Chap. G2 and G3 by V. Gnielinski).
    Page numbers are the printed numbers.
Idelchik equation and page numbers refer to:
    I. E. Idel'chik, Handbook of Hydraulic Resistance: Coefficients of Local Resistance and of Friction,
    Israel Program for Scientific Translations, Jerusalem, 1966 (AEC-tr-6630). Printed page numbers.
Darby equation and page numbers refer to:
    R. Darby, R. P. Chhabra, Chemical Engineering Fluid Mechanics, 3rd ed., CRC Press, 2017.
    Page numbers are the printed numbers.

Units: SI. D is always the INNER (or hydraulic) diameter [m]. Head loss of any item: h = K·v²/(2g),
i.e. ΔP = K·ρv²/2.
"""

import math
import numpy as np
import pandas as pd

# ---- Fast path for single numbers -------------------------------------------------------------------
# The HX march calls the correlations with ONE number at a time (about 500,000 calls per steady solve).
# NumPy is made for arrays: on one number, its set-up costs much more than the arithmetic, and the
# array versions compute every branch (laminar, transition, turbulent) and then choose one.
# So each public function below first checks: are all inputs single numbers? If yes, it uses the
# _s version: the SAME equations, written with Python math, computing only the branch that applies.
# Arrays (tables, plots, checks) still use the NumPy version. Both give the same values (to ~1e-15).
_cbrt = getattr(math, "cbrt", lambda x: math.copysign(abs(x) ** (1.0 / 3.0), x))   # math.cbrt: Python 3.11+


def _num(*v):
    """True if every input is a single number (float, int or NumPy scalar), not an array."""
    for x in v:
        if not isinstance(x, (float, int, np.number)):
            return False
    return True


def _clip01(g):
    """Same as np.clip(g, 0, 1) for one number (NaN stays NaN)."""
    return 0.0 if g < 0.0 else (1.0 if g > 1.0 else g)


# #####################################################################################################
#  PART A   PRESSURE
# #####################################################################################################
#
#  How the pressure equations are used in the model (applied in steady_state_solver.py / hx.py / pressure.py):
#
#    Pipe friction    ΔP_f = f · (L/D) · ρv²/2              [CRANE]  Darcy's formula, Eq. 1-4, p. 1-6
#    Minor loss       ΔP_m = K · ρv²/2                       [CRANE]  Eq. 2-2, p. 2-8  (h_L = K·v²/2g)
#    Equivalent L     K = f · L/D                            [CRANE]  Eq. 2-4, p. 2-8
#    Exit into tank   ΔP_exit = 1.0 · ρv²/2  (K = 1)          [CRANE]  "Pipe exit", K Factor Table, p. A-29
#    Gravity          ΔP_g = ρ · g · Δz                      [CRANE]  elevation term of Bernoulli, Eq. 1-3, p. 1-5
#    K is always used with the velocity of the passage it belongs to (tube, or annulus in the HX)
#                                                            [CRANE]  p. 2-10
#
# =====================================================================================================
#  A1. PIPE FRICTION FACTOR
# =====================================================================================================
#  Darcy friction factor f for laminar, transition and turbulent flow in one explicit equation:
#
#      f = 8 · [ (8/Re)^12 + (A + B)^(-3/2) ]^(1/12)
#      A = [ -2.457 · ln( (7/Re)^0.9 + 0.27·ε/D ) ]^16
#      B = (37530 / Re)^16
#                                                            [DARBY]  Churchill equation, Eq. 6.41, p. 149
#                                                                     (written there in Fanning form, f_F = f/4)
#  - Laminar limit: f -> 64/Re                               [CRANE]  Poiseuille, p. 1-6 (Eq. 1-5 text)
#  - Turbulent: reproduces the Moody chart / Colebrook       [CRANE]  Moody chart, p. A-24
#  - Wall roughness ε of the stainless tubes = 0.0015 mm ("drawn tubing")
#                                                            [CRANE]  relative-roughness chart, p. A-23
#                                                            [DARBY]  Table 6.1, p. 148: drawn stainless, new,
#                                                                     0.0015-0.01 mm
#  Sources
#    R. Darby, R. P. Chhabra, Chemical Engineering Fluid Mechanics, 3rd ed., CRC Press, 2017, Eq. 6.41
#        (Churchill, Chem. Eng. 84(24), 1977).
# -----------------------------------------------------------------------------------------------------
def friction_factor(Re, rel_rough):
    """Churchill Darcy friction factor (Darby & Chhabra Eq. 6.41), laminar through turbulent.
    rel_rough = roughness / inner diameter."""
    if _num(Re, rel_rough):
        Re = max(float(Re), 1e-3)
        A = (-2.457 * math.log((7.0 / Re) ** 0.9 + 0.27 * rel_rough)) ** 16
        B = (37530.0 / Re) ** 16
        return 8.0 * ((8.0 / Re) ** 12 + (A + B) ** -1.5) ** (1.0 / 12.0)
    Re = np.maximum(Re, 1e-3)
    A = (-2.457 * np.log((7.0 / Re) ** 0.9 + 0.27 * rel_rough)) ** 16
    B = (37530.0 / Re) ** 16
    return 8.0 * ((8.0 / Re) ** 12 + (A + B) ** -1.5) ** (1.0 / 12.0)


# =====================================================================================================
#  A2. BENDS                                                     Idelchik, Section VI, pp. 191-197
# =====================================================================================================
#  Bend loss = turning (local) loss + friction along the arc                [IDELCHIK] Eq. 6-1, p. 191
#      ζ = ζ_l + ζ_fr
#  Friction along the arc, any angle                                         [IDELCHIK] Eq. 6-2/6-3, p. 191
#      ζ_fr = 0.0175 · λ · (R0/D_h) · δ°        ( = f · (R/D) · θ, θ in rad)
#      -> already in the pipe friction of the bend segment (f · L/D), so it is NOT added again.
#         (for one 90° bend this equals Crane Eq. 2-19, p. 2-13)
#  Turning loss of a smooth bend (Abramovich)                                [IDELCHIK] Eq. 6-4, p. 195
#      ζ_l = A1 · B1 · C1
#      A1: bend angle  (0.9·sin δ for δ <= 70°; 1.0 at 90°; 0.7 + 0.35·δ/90 for δ >= 100°)
#          tabulated in Diagram 6-2, p. 209, linearly interpolated              Eq. 6-5, p. 195
#      B1: bend radius  B1 = 0.21 / (R0/D_h)^0.5  for R0/D_h >= 1              Eq. 6-6, p. 195
#                       B1 = 0.21 / (R0/D_h)^2.5  for R0/D_h <  1
#      C1: cross-section shape, 1.0 for a circular section                     Diagram 6-2, p. 209
#  Reynolds number effect, 3e3 < Re < 2e5 (constant above 2e5)              [IDELCHIK] Eq. 6-11/6-11a, p. 196
#      ζ_l(Re) = k_Re · ζ_l,   k_Re = 64 · λ_Re   (λ_Re = smooth-pipe friction factor at Re;
#                                                   64 = 1/λ at Re = 2e5); below Re = 3e3: k_Re at 3e3
#  λ: Churchill equation (Darby & Chhabra Eq. 6.41, p. 149), smooth wall.
#
#  HX annulus bends: R0/D_h on the hydraulic diameter, C1 = 1.                             [ASSUMED]
#  Wall roughness: the tubes are hydraulically smooth (u*·ε/ν < 5), so Idelchik's roughness factor
#  k_Δ (Eq. 6-21, p. 198) is 1.
#
#  Source
#    I. E. Idel'chik, Handbook of Hydraulic Resistance (1966 transl.), Section VI, pp. 191-198, Diagram 6-2.
# -----------------------------------------------------------------------------------------------------
IDELCHIK_A1_DEG = [0, 20, 30, 45, 60, 75, 90, 110, 130, 150, 180]     # Diagram 6-2, p. 209
IDELCHIK_A1 = [0.0, 0.31, 0.45, 0.60, 0.78, 0.90, 1.00, 1.13, 1.20, 1.28, 1.40]


def bend_K(Re, R_over_D, angle=90.0, rel_rough=0.0, excess=True):
    """Loss coefficient of one smooth bend, Idelchik Section VI (see the A2 notes above).
    R_over_D : centreline radius / (hydraulic) diameter.   angle : degrees.
    excess   : True (default) = turning loss only, ζ_l = k_Re·A1·B1·C1 (the arc friction is applied
               as pipe friction of the bend segment);  False = ζ_l + arc friction (Eq. 6-1, 6-2).
    rel_rough: roughness / diameter, only for the arc friction when excess=False."""
    Re = np.maximum(np.asarray(Re, float), 1.0)
    rd = float(R_over_D)
    A1 = np.interp(angle, IDELCHIK_A1_DEG, IDELCHIK_A1)                           # Eq. 6-5 / Diagram 6-2
    B1 = 0.21 / rd ** 0.5 if rd >= 1.0 else 0.21 / rd ** 2.5                       # Eq. 6-6
    C1 = 1.0                                                                       # circular
    lam = friction_factor(np.clip(Re, 3e3, 2e5), 0.0)                              # smooth λ
    k_Re = np.where(Re >= 2e5, 1.0, 64.0 * lam)                                    # Eq. 6-11a
    K = k_Re * A1 * B1 * C1                                                        # Eq. 6-4, 6-11
    if not excess:
        K = K + friction_factor(Re, rel_rough) * rd * np.radians(angle)            # Eq. 6-2
    return K


# =====================================================================================================
#  A3. JOINTS
# =====================================================================================================
#  Compression tube union: the salt goes from the tube bore into the union body bore and back.
#  Each step is a sudden area change                                         [CRANE]  p. 2-11
#      sudden enlargement   K1 = (1 - β²)²         Eq. 2-9.1    (K on the SMALL-bore velocity)
#      sudden contraction   K1 = 0.5 · (1 - β²)    Eq. 2-10.1   (K on the SMALL-bore velocity)
#      β = small bore / large bore
#  Union bore: Swagelok SS-1610-6 (1 in tube union), E = 0.88 in             [Swagelok catalog MS-01-140,
#                                                                                  Union table, p. 11]
#  Tube ID 0.870 in (1 in x 0.065 in) -> β = 0.989 -> K = 0.0005 + 0.0113 = 0.012 per union
#  If the union bore is smaller than the tube, the steps are reversed (contraction, then enlargement)
#  and K is moved to the tube velocity by dividing by β⁴.
#  Butt / orbital weld (smooth bore): K = 0
#  (Thermocouple probe drag, K = 1.2·d·L_p/A, is in loop.py: LoopLayout.rebuild)
# -----------------------------------------------------------------------------------------------------
UNION_BORE_IN = 0.88             # Swagelok SS-1610-6 union bore E [inch] (catalog MS-01-140, p. 11)


def union_K(D, bore_in=UNION_BORE_IN):
    """Tube union loss coefficient on the TUBE velocity: Crane Eq. 2-9.1 + 2-10.1 (p. 2-11).
    D: tube inner diameter [m]; bore_in: union body bore [inch]."""
    Db = bore_in * 0.0254
    if Db >= D:                                          # tube -> wider bore -> tube
        b2 = (D / Db) ** 2
        return (1 - b2) ** 2 + 0.5 * (1 - b2)
    b2 = (Db / D) ** 2                                   # tube -> narrower bore -> tube (K on bore velocity)
    return ((1 - b2) ** 2 + 0.5 * (1 - b2)) / b2 ** 2


JOINT_K = {
    "compression_union": union_K,   # Swagelok tube union, Crane Eq. 2-9.1 + 2-10.1 with the union bore
    "butt_weld": 0.0,               # orbital / butt weld, smooth bore
}


def fitting_K(name, Re, D=None):
    """Loss coefficient of one joint, on the tube velocity."""
    if name not in JOINT_K:
        raise KeyError(f"Unknown fitting '{name}'. Available: {', '.join(JOINT_K)}. "
                       f"(For a thermocouple with no fitting, use Thermocouple(name, mount=None).)")
    k = JOINT_K[name]
    if callable(k):
        if D is None:
            raise ValueError(f"'{name}' needs the tube inner diameter D.")
        k = k(D)
    return k + 0.0 * np.asarray(Re, float)


# #####################################################################################################
#  PART B   HEAT TRANSFER
# #####################################################################################################
#  All convection correlations are from the VDI Heat Atlas, 2nd ed. (2010), Part G (V. Gnielinski):
#  G1 straight tubes, G2 concentric annuli, G3 helically coiled tubes. Each chapter gives the laminar,
#  transition and turbulent ranges, so no blending of our own is needed.
#
# =====================================================================================================
#  B1. CONVECTION INSIDE A TUBE (salt in the loop tube; sCO2 in the straight parts of the HX tube)
# =====================================================================================================
#  Laminar, uniform heat flux, thermally + hydrodynamically developing (mean Nu over length l):
#      Nu_lam = { 4.364³ + 0.6³ + (1.953·(Re·Pr·d/l)^(1/3) - 0.6)³ + (0.924·Pr^(1/3)·(Re·d/l)^(1/2))³ }^(1/3)
#                                                       [VDI] G1 Eq. 25 (with Eq. 17, 18, 24), pp. 695-696
#  Turbulent, Re >= 1e4:
#      Nu_turb = (ξ/8)·Re·Pr / [1 + 12.7·(ξ/8)^(1/2)·(Pr^(2/3) - 1)] · [1 + (d/l)^(2/3)]
#      ξ = (1.8·log10 Re - 1.5)^(-2)                    [VDI] G1 Eq. 26 and 27, p. 696
#  Transition, 2300 < Re < 1e4:
#      Nu = (1 - γ)·Nu_lam(2300) + γ·Nu_turb(1e4),   γ = (Re - 2300)/(1e4 - 2300)
#                                                       [VDI] G1 Eq. 29 and 30, p. 696
#  Wall-temperature effect on properties (multiplies Nu):
#      liquids (salt):  (Pr/Pr_w)^0.11                  [VDI] G1 Eq. 40, p. 697
#      gases (sCO2):    (T/T_w)^n,  n = 0.12 for CO2 when heated, n = 0 when cooled (T in K)
#                                                       [VDI] G1 Eq. 41, p. 697
#  d/l: tube diameter over heated length. Loop tubes: l = whole loop (flow is developed); HX: l = HX length.
#  h = Nu · k / D
# -----------------------------------------------------------------------------------------------------
def xi_konakov(Re):
    """Smooth-tube Darcy friction factor used inside the VDI Nusselt equations, VDI G1 Eq. 27."""
    return (1.8 * np.log10(np.asarray(Re, float)) - 1.5) ** -2


def _nu_tube_lam(Re, Pr, d_l):
    """VDI G1 Eq. 25: laminar mean Nu, uniform heat flux, developing flow."""
    nu2 = 1.953 * np.cbrt(Re * Pr * d_l)
    nu3 = 0.924 * np.cbrt(Pr) * np.sqrt(Re * d_l)
    return np.cbrt(4.364 ** 3 + 0.6 ** 3 + (nu2 - 0.6) ** 3 + nu3 ** 3)


def _nu_tube_turb(Re, Pr, d_l):
    """VDI G1 Eq. 26: turbulent mean Nu."""
    xi = xi_konakov(Re)
    return (xi / 8) * Re * Pr / (1 + 12.7 * np.sqrt(xi / 8) * (Pr ** (2 / 3) - 1)) * (1 + d_l ** (2 / 3))


def _nu_tube_lam_s(Re, Pr, d_l):
    """Single-number version of _nu_tube_lam (VDI G1 Eq. 25)."""
    nu2 = 1.953 * _cbrt(Re * Pr * d_l)
    nu3 = 0.924 * _cbrt(Pr) * math.sqrt(Re * d_l)
    return _cbrt(4.364 ** 3 + 0.6 ** 3 + (nu2 - 0.6) ** 3 + nu3 ** 3)


def _nu_tube_turb_s(Re, Pr, d_l):
    """Single-number version of _nu_tube_turb (VDI G1 Eq. 26, 27)."""
    xi = (1.8 * math.log10(Re) - 1.5) ** -2
    return (xi / 8) * Re * Pr / (1 + 12.7 * math.sqrt(xi / 8) * (Pr ** (2 / 3) - 1)) * (1 + d_l ** (2 / 3))


def _nusselt_s(Re, Pr, d_l):
    """Single-number version of nusselt: only the branch that applies is computed."""
    if Re <= 2300.0:
        return _nu_tube_lam_s(max(Re, 1e-6), Pr, d_l)
    if Re >= 1e4:
        return _nu_tube_turb_s(Re, Pr, d_l)
    g = _clip01((Re - 2300.0) / (1e4 - 2300.0))                                     # Eq. 30
    return (1 - g) * _nu_tube_lam_s(2300.0, Pr, d_l) + g * _nu_tube_turb_s(1e4, Pr, d_l)   # Eq. 29


def nusselt(Re, Pr, d_l=0.0):
    """Mean Nusselt number in a straight tube, VDI G1 (Eq. 25, 26, 29). d_l = diameter / heated length."""
    if _num(Re, Pr, d_l):
        return _nusselt_s(float(Re), float(Pr), float(d_l))
    Re, Pr = np.asarray(Re, float), np.asarray(Pr, float)
    lam = _nu_tube_lam(np.maximum(Re, 1e-6), Pr, d_l)
    turb = _nu_tube_turb(np.maximum(Re, 1e4), Pr, d_l)
    g = np.clip((Re - 2300.0) / (1e4 - 2300.0), 0.0, 1.0)                          # Eq. 30
    trans = (1 - g) * _nu_tube_lam(2300.0, Pr, d_l) + g * _nu_tube_turb(1e4, Pr, d_l)   # Eq. 29
    return np.where(Re <= 2300.0, lam, np.where(Re >= 1e4, turb, trans))


def wall_factor_liquid(Pr, Pr_w):
    """(Pr/Pr_w)^0.11, VDI G1 Eq. 40 (valid 0.1 < Pr/Pr_w < 10)."""
    if _num(Pr, Pr_w):
        r = float(Pr) / float(Pr_w)
        return (0.1 if r < 0.1 else (10.0 if r > 10.0 else r)) ** 0.11
    return (np.clip(Pr / Pr_w, 0.1, 10.0)) ** 0.11


def wall_factor_co2(T_C, Tw_C):
    """(T/T_w)^n for CO2, VDI G1 Eq. 41: n = 0.12 when the gas is heated (T < T_w), 0 when cooled."""
    if _num(T_C, Tw_C):
        r = (float(T_C) + 273.15) / (float(Tw_C) + 273.15)
        return r ** 0.12 if r < 1.0 else 1.0
    r = (np.asarray(T_C, float) + 273.15) / (np.asarray(Tw_C, float) + 273.15)
    return np.where(r < 1.0, r ** 0.12, 1.0)


# =====================================================================================================
#  B2. CONVECTION IN AN ANNULUS, HEAT THROUGH THE INNER WALL, OUTER WALL INSULATED (salt side of the HX)
# =====================================================================================================
#  D_h = D_o - D_i;   a = D_i / D_o   (D_i = inner tube OD, D_o = outer tube ID)      [VDI] G2 Eq. 1, 2
#  Laminar (developing):  Nu = (Nu1³ + Nu2³ + Nu3³)^(1/3)                              [VDI] G2 Eq. 13
#      Nu1 = 3.66 + 1.2·a^(-0.8)                                                    Eq. 3
#      Nu2 = 1.615·(1 + 0.14·a^(-1/2))·(Re·Pr·D_h/l)^(1/3)                          Eq. 6, 7
#      Nu3 = (2/(1 + 22·Pr))^(1/6)·(Re·Pr·D_h/l)^(1/2)                              Eq. 12
#  Turbulent, Re >= 1e4:                                                            [VDI] G2 Eq. 14-18, p. 703
#      Nu = (ξ_ann/8)·Re·Pr / [k1 + 12.7·(ξ_ann/8)^(1/2)·(Pr^(2/3) - 1)] · [1 + (D_h/l)^(2/3)] · F_ann
#      k1 = 1.07 + 900/Re - 0.63/(1 + 10·Pr)                                        Eq. 15
#      ξ_ann = (1.8·log10 Re* - 1.5)^(-2)                                           Eq. 16
#      Re* = Re·[(1 + a²)·ln a + (1 - a²)] / [(1 - a)²·ln a]                        Eq. 17
#      F_ann = 0.75·a^(-0.17)                                                       Eq. 18
#  Transition, 2300 < Re < 1e4:  Nu = (1 - γ)·Nu_lam(2300) + γ·Nu_turb(1e4)         [VDI] G2 Eq. 24-32, p. 704
#  Wall effect (salt):  (Pr/Pr_w)^0.11                                              [VDI] G2 Eq. 21 (= G1 Eq. 40)
# -----------------------------------------------------------------------------------------------------
def re_star_annulus(Re, a):
    """VDI G2 Eq. 17: modified Reynolds number of a concentric annulus."""
    la = np.log(a)
    return np.asarray(Re, float) * ((1 + a * a) * la + (1 - a * a)) / ((1 - a) ** 2 * la)


def xi_annulus(Re, a):
    """VDI G2 Eq. 16: Darcy friction factor of a smooth concentric annulus (turbulent)."""
    return (1.8 * np.log10(re_star_annulus(Re, a)) - 1.5) ** -2


def _nu_ann_lam(Re, Pr, a, dh_l):
    x = Re * Pr * dh_l
    nu1 = 3.66 + 1.2 * a ** -0.8
    nu2 = 1.615 * (1 + 0.14 * a ** -0.5) * np.cbrt(x)
    nu3 = (2.0 / (1 + 22 * Pr)) ** (1 / 6) * np.sqrt(x)
    return np.cbrt(nu1 ** 3 + nu2 ** 3 + nu3 ** 3)


def _nu_ann_turb(Re, Pr, a, dh_l):
    xi = xi_annulus(Re, a)
    k1 = 1.07 + 900.0 / Re - 0.63 / (1 + 10 * Pr)
    return ((xi / 8) * Re * Pr / (k1 + 12.7 * np.sqrt(xi / 8) * (Pr ** (2 / 3) - 1))
            * (1 + dh_l ** (2 / 3)) * 0.75 * a ** -0.17)


def _nu_ann_lam_s(Re, Pr, a, dh_l):
    """Single-number version of _nu_ann_lam (VDI G2 Eq. 3, 6, 7, 12, 13)."""
    x = Re * Pr * dh_l
    nu1 = 3.66 + 1.2 * a ** -0.8
    nu2 = 1.615 * (1 + 0.14 * a ** -0.5) * _cbrt(x)
    nu3 = (2.0 / (1 + 22 * Pr)) ** (1 / 6) * math.sqrt(x)
    return _cbrt(nu1 ** 3 + nu2 ** 3 + nu3 ** 3)


def _nu_ann_turb_s(Re, Pr, a, dh_l):
    """Single-number version of _nu_ann_turb (VDI G2 Eq. 14-18)."""
    la = math.log(a)
    re_star = Re * ((1 + a * a) * la + (1 - a * a)) / ((1 - a) ** 2 * la)            # Eq. 17
    xi = (1.8 * math.log10(re_star) - 1.5) ** -2                                    # Eq. 16
    k1 = 1.07 + 900.0 / Re - 0.63 / (1 + 10 * Pr)
    return ((xi / 8) * Re * Pr / (k1 + 12.7 * math.sqrt(xi / 8) * (Pr ** (2 / 3) - 1))
            * (1 + dh_l ** (2 / 3)) * 0.75 * a ** -0.17)


def _nusselt_annulus_inner_s(Re, Pr, a, dh_l):
    """Single-number version of nusselt_annulus_inner: only the branch that applies is computed."""
    if Re <= 2300.0:
        return _nu_ann_lam_s(max(Re, 1e-6), Pr, a, dh_l)
    if Re >= 1e4:
        return _nu_ann_turb_s(Re, Pr, a, dh_l)
    g = _clip01((Re - 2300.0) / (1e4 - 2300.0))
    return (1 - g) * _nu_ann_lam_s(2300.0, Pr, a, dh_l) + g * _nu_ann_turb_s(1e4, Pr, a, dh_l)


def nusselt_annulus_inner(Re, Pr, a, dh_l=0.0):
    """Mean Nu at the inner wall of a concentric annulus (outer wall insulated), VDI G2."""
    if _num(Re, Pr, a, dh_l):
        return _nusselt_annulus_inner_s(float(Re), float(Pr), float(a), float(dh_l))
    Re, Pr = np.asarray(Re, float), np.asarray(Pr, float)
    lam = _nu_ann_lam(np.maximum(Re, 1e-6), Pr, a, dh_l)
    turb = _nu_ann_turb(np.maximum(Re, 1e4), Pr, a, dh_l)
    g = np.clip((Re - 2300.0) / (1e4 - 2300.0), 0.0, 1.0)
    trans = (1 - g) * _nu_ann_lam(2300.0, Pr, a, dh_l) + g * _nu_ann_turb(1e4, Pr, a, dh_l)
    return np.where(Re <= 2300.0, lam, np.where(Re >= 1e4, turb, trans))


def friction_factor_annulus(Re, a, rel_rough=0.0):
    """Darcy friction factor of the annulus (on D_h): laminar/rough-wall part from the Churchill equation,
    turbulent smooth annulus from VDI G2 Eq. 16-17 (applied as the ratio xi_ann/xi_tube, as Idelchik
    Eq. 2-20 λ_an = k_an·λ); between Re 2300 and 1e4 the ratio is interpolated as VDI G1 Eq. 30."""
    Re = np.asarray(Re, float)
    f = friction_factor(Re, rel_rough)
    Ret = np.maximum(Re, 1e4)
    k_an = xi_annulus(Ret, a) / xi_konakov(Ret)
    g = np.clip((Re - 2300.0) / (1e4 - 2300.0), 0.0, 1.0)
    return f * (1 + g * (k_an - 1))


# =====================================================================================================
#  B2b. HELICALLY COILED TUBE (sCO2 in the HX coil)                               [VDI] G3, pp. 709-711
# =====================================================================================================
#  d/D = tube ID / coil diameter
#  Re_crit = 2300·[1 + 8.6·(d/D)^0.45]                                              Eq. 4, p. 709
#  Laminar:   Nu = 3.66 + 0.08·[1 + 0.8·(d/D)^0.9]·Re^m·Pr^(1/3),  m = 0.5 + 0.2903·(d/D)^0.194   Eq. 12
#  Turbulent, Re > 2.2e4:  Nu = (ξ/8)·Re·Pr / [1 + 12.7·(ξ/8)^(1/2)·(Pr^(2/3) - 1)]                 Eq. 13
#             ξ = 0.3164/Re^0.25 + 0.03·(d/D)^0.5                                                Eq. 14
#  Transition, Re_crit < Re < 2.2e4:  Nu = γ·Nu_lam(Re_crit) + (1 - γ)·Nu_turb(2.2e4),
#             γ = (2.2e4 - Re)/(2.2e4 - Re_crit)                                     Eq. 15, 16, p. 711
#  (wall-property factors of Eq. 12-14 applied separately, as in B1)
# -----------------------------------------------------------------------------------------------------
def re_crit_coil(dD):
    """VDI G3 Eq. 4."""
    return 2300.0 * (1 + 8.6 * dD ** 0.45)


def xi_coil(Re, dD):
    """VDI G3 Eq. 14 (wall-viscosity factor taken separately)."""
    return 0.3164 * np.asarray(Re, float) ** -0.25 + 0.03 * dD ** 0.5


def _nu_coil_lam(Re, Pr, dD):
    m = 0.5 + 0.2903 * dD ** 0.194
    return 3.66 + 0.08 * (1 + 0.8 * dD ** 0.9) * Re ** m * Pr ** (1 / 3)


def _nu_coil_turb(Re, Pr, dD):
    xi = xi_coil(Re, dD)
    return (xi / 8) * Re * Pr / (1 + 12.7 * np.sqrt(xi / 8) * (Pr ** (2 / 3) - 1))


def _nu_coil_lam_s(Re, Pr, dD):
    """Single-number version of _nu_coil_lam (VDI G3 Eq. 12)."""
    m = 0.5 + 0.2903 * dD ** 0.194
    return 3.66 + 0.08 * (1 + 0.8 * dD ** 0.9) * Re ** m * Pr ** (1 / 3)


def _nu_coil_turb_s(Re, Pr, dD):
    """Single-number version of _nu_coil_turb (VDI G3 Eq. 13, 14)."""
    xi = 0.3164 * Re ** -0.25 + 0.03 * dD ** 0.5
    return (xi / 8) * Re * Pr / (1 + 12.7 * math.sqrt(xi / 8) * (Pr ** (2 / 3) - 1))


def _nusselt_coil_s(Re, Pr, dD):
    """Single-number version of nusselt_coil: only the branch that applies is computed."""
    Rc = 2300.0 * (1 + 8.6 * dD ** 0.45)                                              # Eq. 4
    if Re <= Rc:
        return _nu_coil_lam_s(max(Re, 1e-6), Pr, dD)
    if Re >= 2.2e4:
        return _nu_coil_turb_s(Re, Pr, dD)
    g = _clip01((2.2e4 - Re) / (2.2e4 - Rc))                                          # Eq. 16
    return g * _nu_coil_lam_s(Rc, Pr, dD) + (1 - g) * _nu_coil_turb_s(2.2e4, Pr, dD)  # Eq. 15


def nusselt_coil(Re, Pr, dD):
    """Mean Nu in a helically coiled tube, VDI G3 Eq. 4, 12, 13, 15, 16."""
    if _num(Re, Pr, dD):
        return _nusselt_coil_s(float(Re), float(Pr), float(dD))
    Re, Pr = np.asarray(Re, float), np.asarray(Pr, float)
    Rc = re_crit_coil(dD)
    lam = _nu_coil_lam(np.maximum(Re, 1e-6), Pr, dD)
    turb = _nu_coil_turb(np.maximum(Re, 2.2e4), Pr, dD)
    g = np.clip((2.2e4 - Re) / (2.2e4 - Rc), 0.0, 1.0)
    trans = g * _nu_coil_lam(Rc, Pr, dD) + (1 - g) * _nu_coil_turb(2.2e4, Pr, dD)
    return np.where(Re <= Rc, lam, np.where(Re >= 2.2e4, turb, trans))


# =====================================================================================================
#  B3. CONDUCTION THROUGH THE TUBE WALL
# =====================================================================================================
#  Cylindrical shell:  R_wall = ln(r2/r1) / (2·π·k·L)   ->  UA = 2·π·k·L / ln(r2/r1)
#                                                       [INCROPERA] Eq. 3.33, p. 136
#  k = SS316L conductivity k(T) from properties.py (Kim, ANL-75-55, 1975)
# -----------------------------------------------------------------------------------------------------
def wall_conduction_UA(D_inner, wall_t, k_wall, length):
    """Conductance through the tube wall [W/K] for a given length (cylindrical shell)."""
    r1 = D_inner / 2
    r2 = r1 + wall_t
    return 2 * np.pi * k_wall * length / np.log(r2 / r1)


# =====================================================================================================
#  B4. SALT FILM + TUBE WALL IN SERIES (one loop cell)
# =====================================================================================================
#  1/hA = 1/(h·π·D·dx) + 1/UA_wall,   h from B1 with Re = 4·m/(π·D·μ)            [INCROPERA] series resistances, Eq. 3.34, p. 136
#  (thermal resistances in series)
# -----------------------------------------------------------------------------------------------------
def salt_wall_hA(salt, T, m, D, wall_t, dx, wall, d_l=0.0, Tw=None):
    """Salt-side convection in series with tube-wall conduction for one cell.
    Returns (hA [W/K], h [W/m²-K]). Properties at the salt temperature T [°C];
    Tw: inner-wall temperature for the (Pr/Pr_w)^0.11 factor (None = factor 1)."""
    cp, mu, k = float(salt.cp(T)), float(salt.mu(T)), float(salt.k(T))
    Re = 4.0 * m / (np.pi * D * mu)
    Pr = cp * mu / k
    h = float(nusselt(Re, Pr, d_l)) * k / D                                       # B1, VDI G1
    if Tw is not None:
        Pr_w = float(salt.cp(Tw)) * float(salt.mu(Tw)) / float(salt.k(Tw))
        h *= float(wall_factor_liquid(Pr, Pr_w))                                  # VDI G1 Eq. 40
    k_w = float(wall.k(T))
    hA = 1.0 / (1.0 / (h * np.pi * D * dx) + 1.0 / wall_conduction_UA(D, wall_t, k_w, dx))   # B3 in series
    return hA, h


# =====================================================================================================
#  B5. HEAT LOSS TO THE ROOM (insulation + outside air), per metre of tube
# =====================================================================================================
#  U' = 2·π / [ ln(r3/r2)/k_ins + 1/(h_out·r3) ]   [W/m-K]                        [INCROPERA] Eq. 3.34, p. 136
#      r2 = tube outer radius, r3 = r2 + insulation thickness
#
#  Insulation conductivity k_ins: Alpha Temp-Mat (E-glass needled mat), manufacturer data sheet
#  #13412 Rev L (2017), "K value for 1 inch thick" at the mean temperature of the insulation:
#      T_mean [°C]      24      149     260     371
#      k [W/m-K]     0.0418  0.0577  0.0721  0.0937     (BTU·in/h·ft²·°F x 0.144228)
#  Quadratic fit (max error 0.0011 W/m-K over 24-371 °C):
#      k_ins(T) = 0.039884 + 9.1244e-5·T + 1.4248e-7·T²      T = mean insulation temperature [°C]
#  T_mean = (T_wall + T_surface)/2; T_surface follows from the heat flow (a few fixed-point steps).
#  h_out (outside air) is a solver input.
# -----------------------------------------------------------------------------------------------------
TEMP_MAT_K = (1.4248e-07, 9.1244e-05, 3.9884e-02)        # k [W/m-K] vs T [°C], highest power first


def k_temp_mat(T_mean_C):
    """Alpha Temp-Mat conductivity [W/m-K] at the mean insulation temperature [°C] (data sheet fit)."""
    return np.polyval(TEMP_MAT_K, np.asarray(T_mean_C, float))


def insulation_U(D_inner, wall_t, ins_t, k_ins=k_temp_mat, h_out=10.0, T_wall=None, T_amb=25.0):
    """Heat-loss conductance per metre of tube [W/m-K]: insulation, then air.
    k_ins : a number [W/m-K], or a function of the mean insulation temperature [°C]
            (default: Alpha Temp-Mat data sheet, k_temp_mat)
    h_out : outside air coefficient [W/m²-K]
    T_wall, T_amb : tube outer-wall and room temperature [°C] (needed only when k_ins is a function;
            T_wall None -> k at 300 °C mean)"""
    r1 = D_inner / 2 + wall_t
    r2 = r1 + ins_t
    if not callable(k_ins):
        return 2 * np.pi / (np.log(r2 / r1) / k_ins + 1.0 / (h_out * r2))
    if T_wall is None:
        return 2 * np.pi / (np.log(r2 / r1) / float(k_ins(300.0)) + 1.0 / (h_out * r2))
    Ts = T_amb
    for _ in range(6):                                   # surface temperature <-> k(T_mean)
        k = float(k_ins(0.5 * (T_wall + Ts)))
        U = 2 * np.pi / (np.log(r2 / r1) / k + 1.0 / (h_out * r2))
        Ts = T_amb + U * (T_wall - T_amb) / (h_out * 2 * np.pi * r2)
    return U


# #####################################################################################################
#  PART C   CHECK TABLES
# #####################################################################################################
def correlation_check(D_inner, wall_t, roughness, k_wall=18.25, ins_t=0.05, k_ins=k_temp_mat,
                      h_out=10.0, Pr=10.0, R_over_D=None):
    """Check tables for the correlations. Returns {title: DataFrame}."""
    Re = np.array([1000, 3000, 1e4, 1e5])
    out = {}
    t = pd.DataFrame({"Re": Re, "friction factor": friction_factor(Re, roughness / D_inner),
                      f"Nu (Pr={Pr:g})": nusselt(Re, np.full(len(Re), Pr))})
    if R_over_D is not None:
        t[f"K 90° bend (R/D={R_over_D:.2f})"] = bend_K(Re, R_over_D, 90.0)
    out["Friction, Nusselt and bend K"] = t.round(4)
    out["Wall and insulation"] = pd.DataFrame([
        ("Wall conduction per metre", f"{wall_conduction_UA(D_inner, wall_t, k_wall, 1.0):.1f} W/K  (k = {k_wall:.2f})"),
        ("Insulation U' per metre", f"{insulation_U(D_inner, wall_t, ins_t, k_ins, h_out):.3f} W/m-K  "
                                    f"({ins_t*100:.0f} cm, k at 300 °C mean)"),
        ("Compression union K", f"{union_K(D_inner):.4f}  (Crane Eq. 2-9.1 + 2-10.1, bore {UNION_BORE_IN} in)"),
    ], columns=["item", "value"])
    return out
