"""
references.py
=============
This file lists the source of each equation, correlation and property in the MS Loop model.

Contents:
    Part 1  Reference list      REFERENCES = {key: (citation, DOI or URL)}
    Part 2  Equation list       EQUATIONS = the equations of the model, their location in the code, their sources and notes
    Part 3  PDF                 references_pdf(path) writes Part 1 and Part 2 to a PDF (Cell 15)

The text "ASSUMPTION" in a note identifies a modelling choice or an estimate.
These items have no published source.
Replace them with measured or published values when they are available.
"""

import os
import datetime

# =====================================================================
#  PART 1 - REFERENCE LIST
# =====================================================================
# Each item has this structure:
#     "key": ("full citation", "DOI or URL")
# The key is a short name. Part 2 uses the key to identify the source.
# If a source has no DOI or URL, the second text is empty ("").
#
# The sequence of the items gives the reference number.
# The first item is [1], the second item is [2], and so on.
# If you add a new reference, add it at the end.
# If you add it in the middle, the numbers of the subsequent references change.

REFERENCES = {
    # ---- properties ----
    "SerranoLopez2013": (
        "R. Serrano-López, J. Fradera, S. Cuesta-López, \"Molten salts database for energy applications,\" "
        "Chemical Engineering and Processing: Process Intensification, vol. 73, pp. 87–102, 2013 "
        "(HITEC: density, viscosity, specific heat, thermal conductivity, melting point).",
        "https://doi.org/10.1016/j.cep.2013.07.008"),
    
    "Kim1975": (
        "C. S. Kim, \"Thermophysical Properties of Stainless Steels,\" Argonne National Laboratory, "
        "Report ANL-75-55, 1975.",
        "https://www.osti.gov/biblio/4152287"),
    
    "Bell2014": (
        "CoolProp: I. H. Bell, J. Wronski, S. Quoilin, V. Lemort, \"Pure and pseudo-pure fluid thermophysical "
        "property evaluation and the open-source thermophysical property library CoolProp,\" Industrial & "
        "Engineering Chemistry Research, vol. 53, no. 6, pp. 2498–2508, 2014 (all sCO2 properties).",
        "https://doi.org/10.1021/ie4033999"),
    
    # ---- hydraulics ----
    "Crane410": (
        "Crane Co., \"Flow of Fluids Through Valves, Fittings, and Pipe,\" Technical Paper No. 410 (TP-410), "
        "Crane Co., Stamford, CT (Re Eq. 1-2; Bernoulli with losses Eq. 1-3; Darcy Eq. 1-4/1-5; K Eq. 2-2/2-4; "
        "sudden enlargement/contraction Eq. 2-9.1/2-10.1; roughness p. A-23; exit loss K = 1, p. A-29).",
        ""),
    
    "Idelchik1966": (
        "I. E. Idel'chik, Handbook of Hydraulic Resistance: Coefficients of Local Resistance and of Friction, "
        "translated from Russian (Gosenergoizdat, Moscow, 1960), Israel Program for Scientific Translations, "
        "Jerusalem, 1966, AEC-tr-6630 (bends, Section VI: Eq. 6-1 to 6-6 and 6-11, Diagram 6-2, pp. 191–209; annulus "
        "friction Eq. 2-20, p. 59).",
        ""),
    
    "Darby2017": (
        "R. Darby, R. P. Chhabra, Chemical Engineering Fluid Mechanics, 3rd ed., CRC Press, Boca Raton, 2017, "
        "ISBN 978-1-4987-2442-5 (Churchill friction factor Eq. 6.41, p. 149; roughness Table 6.1, p. 148).",
        ""),

    
    # ---- heat transfer ----
    "Incropera": (
        "T. L. Bergman, A. S. Lavine, F. P. Incropera, D. P. DeWitt, Fundamentals of Heat and Mass Transfer, "
        "7th ed., Wiley, 2011 (energy balance Eq. 8.34/8.37; cylinder drag Fig. 7.9; conduction resistances "
        "Eq. 3.33/3.34; overall U Eq. 11.5; LMTD Eq. 11.15).",
        ""),
    
    "VDI2010": (
        "VDI e. V. (ed.), VDI Heat Atlas, 2nd ed., Springer, Berlin/Heidelberg, 2010 (V. Gnielinski, "
        "Chap. G1 Heat Transfer in Pipe Flow, pp. 693–700; Chap. G2 Heat Transfer in Concentric Annular and "
        "Parallel Plate Ducts, pp. 701–708; Chap. G3 Heat Transfer in Helically Coiled Tubes, pp. 709–712).",
        "https://doi.org/10.1007/978-3-540-77877-6"),

    # ---- transient model: discretization, time integration, validation ----
    "Patankar1980": (
        "S. V. Patankar, Numerical Heat Transfer and Fluid Flow, Hemisphere, Washington DC, 1980 "
        "(finite-volume energy balances, upwind scheme for convection, Chap. 4 and 5).",
        ""),

    "Schiesser1991": (
        "W. E. Schiesser, The Numerical Method of Lines: Integration of Partial Differential Equations, "
        "Academic Press, San Diego, 1991 (space discretized first, then the ODE system integrated in time).",
        ""),

    "Shampine1997": (
        "L. F. Shampine, M. W. Reichelt, \"The MATLAB ODE Suite,\" SIAM Journal on Scientific Computing, "
        "vol. 18, no. 1, pp. 1–22, 1997 (variable-order BDF/NDF method of orders 1–5, used by SciPy BDF).",
        "https://doi.org/10.1137/S1064827594276424"),

    "Virtanen2020": (
        "P. Virtanen et al., \"SciPy 1.0: fundamental algorithms for scientific computing in Python,\" "
        "Nature Methods, vol. 17, pp. 261–272, 2020 (scipy.integrate.solve_ivp).",
        "https://doi.org/10.1038/s41592-019-0686-2"),

    "Hairer1996": (
        "E. Hairer, G. Wanner, Solving Ordinary Differential Equations II: Stiff and Differential-Algebraic "
        "Problems, 2nd ed., Springer, Berlin, 1996 (stiffness; Radau IIA method of order 5, used by SciPy Radau).",
        "https://doi.org/10.1007/978-3-642-05221-7"),

    "Curtis1974": (
        "A. R. Curtis, M. J. D. Powell, J. K. Reid, \"On the estimation of sparse Jacobian matrices,\" "
        "IMA Journal of Applied Mathematics, vol. 13, no. 1, pp. 117–119, 1974 (finite-difference Jacobian "
        "with a known sparsity pattern, used by SciPy with jac_sparsity).",
        "https://doi.org/10.1093/imamat/13.1.117"),

    "Lappalainen2019": (
        "J. Lappalainen, E. Hakkarainen, T. Sihvonen, M. M. Rodríguez-García, V. Alopaeus, \"Modelling a molten "
        "salt thermal energy system – A validation study,\" Applied Energy, vol. 233–234, pp. 126–145, 2019 "
        "(dynamic model of a salt loop: calibration on one part of the data, validation on the other part).",
        "https://doi.org/10.1016/j.apenergy.2018.10.009"),

    "Fei2021": (
        "T. Fei et al., \"MSRE transient benchmarks using SAM,\" EPJ Web of Conferences, vol. 247, 07008, "
        "2021 (PHYSOR 2020) (steady pump curve used during pump transients).",
        "https://doi.org/10.1051/epjconf/202124707008"),
}


# ---- 1.1  Reference numbers -------------------------------------------
# _NUM gives the number of each reference.
# Example: _NUM["SerranoLopez2013"] gives 1.

_NUM = {k: i + 1 for i, k in enumerate(REFERENCES)}


def _refs(keys):
    """Change a list of reference keys into a text with reference numbers.

    Example: _refs(["Crane410", "Darby2017"]) gives "[4], [6]".
    If a key is not in REFERENCES, the function stops with a KeyError.
    """
    return ", ".join(f"[{_NUM[k]}]" for k in keys)


# =====================================================================
#  PART 2 - EQUATION LIST
# =====================================================================
# Each item is a tuple with six parts, in this sequence:
#     1. group       The table that shows the item in the PDF
#                    ("Properties", "Hydraulics", "Heat transfer" or "Transient").
#     2. item        The short name of the equation.
#     3. equation    The equation or the value.
#     4. where       The location in the code ("file.py: function").
#     5. keys        The list of reference keys from Part 1.
#                    An empty list [] means that the item has no source.
#     6. note        Page numbers, equation numbers, limits and assumptions.
#
# If you change an equation in the code, also change its item here.
# Then the PDF agrees with the code.

EQUATIONS = [
    # ---------------- properties ----------------
    # ---------------- HITEC Salt ----------------
    ("Properties", "HITEC density",
     "ρ = 2279.799 − 0.7324·T [K]   (kg/m³), 448–773 K",
     "properties.py: HitecSalt.rho", ["SerranoLopez2013"],
     "SAM-NREL correlation recommended by the review; ±0.09 % from the average of sources."),
    
    ("Properties", "HITEC viscosity",
     "μ = exp(−4.343 − 2.0143·(ln(T[K] − 273) − 5.011))   (Pa·s), 525–773 K",
     "properties.py: HitecSalt.mu", ["SerranoLopez2013"],
     "Correlation as given in the Serrano-López review (±3.65 %)."),
    
    ("Properties", "HITEC cp, k",
     "cp = 1560 J/kg·K,  k = 0.48 W/m·K (constant)",
     "properties.py: HitecSalt.cp, .k", ["SerranoLopez2013"],
     "Recommended constants (±2.45 % and ±4.36 %). Melting point 142 °C."),

     # ---------------- SS316 ----------------
    
    ("Properties", "SS316L conductivity",
     "k = 9.248 + 0.01571·T [K]   (W/m·K)",
     "properties.py: SS316L.k", ["Kim1975"],
     "Kim Eq. for 316L solid, converted from W/cm·K."),
    
    ("Properties", "SS316L specific heat",
     "cp = 459.02 + 0.1328·T [K]   (J/kg·K)",
     "properties.py: SS316L.cp", ["Kim1975"],
     "Kim cp = 0.1097 + 3.174e-5·T cal/g·K, converted to J/kg·K."),
    
    ("Properties", "SS316L density",
     "ρ = 8085 kg/m³ (constant)",
     "properties.py: SS316L.rho", ["Kim1975"],
     "ASSUMPTION: Kim's leading constant only; Kim's full fit gives ≈7830 kg/m³ at 300 °C. "
     "Not used in steady state (wall heat capacity matters for transients)."),

     # ---------------- sCO2----------------
    
    ("Properties", "sCO2 thermodynamics",
     "h, ρ, cp from the Helmholtz-energy EOS via CoolProp (HEOS backend)",
     "properties.py: SCO2;  hx.py: TubeInTube", ["Bell2014"], "CoolProp (HEOS backend)."),
    
    ("Properties", "sCO2 transport",
     "μ and k of CO2 via CoolProp",
     "properties.py: SCO2", ["Bell2014"],
     "CoolProp."),

    # ---------------- hydraulics ----------------
    ("Hydraulics", "Pipe friction pressure drop",
     "ΔP_f = f·(L/D_h)·ρv²/2   (Darcy–Weisbach)",
     "steady_state_solver.py: _loop_dp;  loop.py: section_losses", ["Crane410"],
     "Crane Eq. 1-4, p. 1-6 (also Incropera Eq. 8.22a, p. 522)."),
    
    ("Hydraulics", "Darcy friction factor",
     "f = 8[(8/Re)¹² + (A+B)^(−3/2)]^(1/12),  A = [−2.457 ln((7/Re)^0.9 + 0.27ε/D)]¹⁶,  B = (37530/Re)¹⁶",
     "correlations.py: friction_factor", ["Darby2017"],
     "Churchill equation, Darby & Chhabra Eq. 6.41, p. 149 (Fanning form; Darcy f = 4 × Fanning)."),
    
    ("Hydraulics", "Minor losses",
     "ΔP_m = K·ρv²/2", "steady_state_solver.py: _loop_dp;  loop.py: Segment.K_total", ["Crane410"],
     "Crane Eq. 2-2, p. 2-8."),
    
    ("Hydraulics", "Bend turning loss",
     "ζ_l = k_Re·A1·B1·C1;  A1 = angle factor (Diagram 6-2), B1 = 0.21/(R/D)^0.5, C1 = 1;  k_Re = 64·λ_Re for 3e3 < Re < 2e5, 1 above",
     "correlations.py: bend_K;  loop.py: Segment.K_total;  hx.py: _pressure", ["Idelchik1966", "Darby2017"],
     "Idelchik Eq. 6-4, 6-5, 6-6 (p. 195), Eq. 6-11/6-11a (p. 196), Diagram 6-2 (p. 209); A1 linearly interpolated between tabulated angles. λ_Re = smooth-pipe Churchill f (Darby & Chhabra Eq. 6.41, p. 149). Applies to the loop bends and the HX 180° bends (salt annulus on D_h, sCO2 tube R/d = 12.2). Roughness factor k_Δ = 1 (hydraulically smooth tubes)."),
    
    ("Hydraulics", "Bend friction along the arc",
     "ζ = ζ_l + ζ_fr,  ζ_fr = 0.0175·λ·(R/D)·δ°  (= f·L_arc/D)",
     "correlations.py: bend_K(excess=True);  steady_state_solver.py: _loop_dp", ["Idelchik1966"],
     "Idelchik Eq. 6-1 and 6-2/6-3, p. 191 (= Crane Eq. 2-19 at 90°). The arc friction is the pipe friction of the bend segment (f·L/D), so only ζ_l is added as a minor loss."),
    
    ("Hydraulics", "Compression union",
     "K = (1 − β²)² + 0.5·(1 − β²),  β = tube ID / union bore  (enlargement + contraction, tube velocity)",
     "correlations.py: union_K, JOINT_K", ["Crane410"],
     "Crane Eq. 2-9.1 and 2-10.1, p. 2-11. Union bore 0.88 in: Swagelok SS-1610-6 (Gaugeable Tube Fittings "
     "catalog MS-01-140, Union table, p. 11). Tube ID 0.870 in -> K ≈ 0.012 per union. Butt weld K = 0."),
    
    ("Hydraulics", "Immersion TC probe",
     "K = C_d·d·L_p/A,  C_d ≈ 1.2 (circular cylinder)",
     "loop.py: LoopLayout.rebuild (Thermocouple)", ["Incropera"],
     "C_d ≈ 1.2: smooth cylinder in cross flow, Incropera Fig. 7.9, p. 456 (C_D defined Eq. 7.50, p. 455). "
     "Probe drag referred to the tube velocity; L_p = immersion length = D/2 (probe tip at the tube centreline, as installed)."),
    
    ("Hydraulics", "Exit loss into tank",
     "ΔP_exit = ρv²/2  (K = 1)",
     "steady_state_solver.py: _loop_dp", ["Crane410"], ""),
    
    ("Hydraulics", "Hydrostatic / buoyancy",
     "ΔP_static = ρ_tank·g·(z_top − z_salt);  ΔP_buoy = Σ(ρ − ρ_tank)·g·Δz",
     "steady_state_solver.py: _loop_dp;  loop.py: static_head", ["Crane410"],
     "Elevation term of Crane Eq. 1-3, p. 1-5. z_top = return outlet ('full') or highest point ('free_fall')."),
    
    ("Hydraulics", "Pressure along the loop",
     "P_{i+1} = P_i − ΔP_f − ΔP_m − ρ_i·g·Δz;  P_pump,out = ρg(z_salt − z_pump) + ΔP_pump − ρv²/2",
     "pressure.py: pressure_along_loop", ["Crane410"],
     "Crane Eq. 1-3, p. 1-5 (Bernoulli with losses). Outlet check = 0 Pa at the free jet."),
    
    ("Hydraulics", "Pump curve and VFD",
     "H = a + bQ + cQ² at N₀;  H = a·s² + b·s·Q + c·Q²,  s = N/N₀ = f/f_rated·(N_rated/N₀)",
     "pump.py: Pump", [],
     "Least-squares fit of the manufacturer datasheet; affinity laws Q∝N, H∝N² (standard, not cited)."),
    
    ("Hydraulics", "Operating point / fill",
     "Solve ΔP_pump(Q, N) = ΔP_loop(Q);  fill Hz from shut-off head = z_max − z_salt",
     "steady_state_solver.py: _flow_from_pump;  loop.py: fill_hz", [], "Root finding on the flow rate (numerical method, not cited)."),

    # ---------------- heat transfer ----------------
    ("Heat transfer", "Tube Nu (laminar, transition, turbulent)",
     "Re ≤ 2300: Nu = {4.364³ + 0.6³ + (1.953·(Re·Pr·d/l)^⅓ − 0.6)³ + (0.924·Pr^⅓·(Re·d/l)^½)³}^⅓;  Re ≥ 1e4: Nu = (ξ/8)·Re·Pr/[1 + 12.7·(ξ/8)^½·(Pr^⅔ − 1)]·[1 + (d/l)^⅔], ξ = (1.8·log10 Re − 1.5)^−2;  between: Nu = (1 − γ)·Nu_lam(2300) + γ·Nu_turb(1e4), γ = (Re − 2300)/(1e4 − 2300)",
     "correlations.py: nusselt;  steady_state_solver.py: _cell;  hx.py: _co2_h_f", ["VDI2010"],
     "VDI Heat Atlas G1 Eq. 25 (pp. 695–696), Eq. 26/27 and 29/30 (p. 696). Uniform heat flux. l = whole loop length for the loop tubes (developed flow), HX length for the HX."),
    
    ("Heat transfer", "Annulus Nu (inner wall heated, outer insulated)",
     "Re ≤ 2300: Nu = (Nu1³ + Nu2³ + Nu3³)^⅓, Nu1 = 3.66 + 1.2·a^−0.8, Nu2 = 1.615·(1 + 0.14·a^−½)·(Re·Pr·D_h/l)^⅓, Nu3 = (2/(1 + 22·Pr))^⅙·(Re·Pr·D_h/l)^½;  Re ≥ 1e4: Nu = (ξ_ann/8)·Re·Pr/[k1 + 12.7·(ξ_ann/8)^½·(Pr^⅔ − 1)]·[1 + (D_h/l)^⅔]·0.75·a^−0.17, k1 = 1.07 + 900/Re − 0.63/(1 + 10·Pr);  between: γ-interpolation",
     "correlations.py: nusselt_annulus_inner;  hx.py: _salt_h", ["VDI2010"],
     "VDI Heat Atlas G2 Eq. 3, 6, 7, 12, 13 (p. 702–703), Eq. 14–18 (p. 703), Eq. 24–32 (p. 704). a = D_i/D_o, l = HX length."),
    
    ("Hydraulics", "Annulus friction factor",
     "f_ann = f·[1 + γ·(ξ_ann/ξ − 1)],  ξ_ann = (1.8·log10 Re* − 1.5)^−2,  Re* = Re·[(1 + a²)·ln a + (1 − a²)]/[(1 − a)²·ln a],  ξ = (1.8·log10 Re − 1.5)^−2,  γ = (Re − 2300)/(1e4 − 2300) clipped to 0…1",
     "correlations.py: friction_factor_annulus;  steady_state_solver.py: _loop_dp;  hx.py", ["VDI2010", "Idelchik1966", "Darby2017"],
     "Turbulent smooth annulus: VDI G2 Eq. 16–17, p. 703, applied as λ_an = k_an·λ (Idelchik Eq. 2-20, p. 59) with k_an = ξ_ann/ξ (VDI G1 Eq. 27); f = Churchill (Darby & Chhabra Eq. 6.41) for laminar flow and roughness; interpolated between Re 2300 and 1e4 as VDI G1 Eq. 30."),
    
    ("Heat transfer", "Wall-temperature property correction",
     "salt (liquid): Nu × (Pr/Pr_w)^0.11;  sCO2 (gas): Nu × (T/T_w)^0.12 when heated (T in K), × 1 when cooled;  h = Nu·k/D_h",
     "correlations.py: wall_factor_liquid, wall_factor_co2, salt_wall_hA;  hx.py: _salt_h, _co2_h_f", ["VDI2010"],
     "VDI Heat Atlas G1 Eq. 40 and 41, p. 697 (n = 0.12 quoted for carbon dioxide); G2 Eq. 21. Pr_w and T_w at the inner-wall temperature (loop cells) or the wall node (HX)."),
    
    ("Heat transfer", "Tube-wall conduction",
     "R_w = ln(r₂/r₁)/(2πk_w L)", "correlations.py: wall_conduction_UA;  hx.py", ["Incropera"],
     "Incropera Eq. 3.33, p. 136."),
    
    ("Heat transfer", "Insulation + outside air",
     "U' = 2π / [ln(r₃/r₂)/k_ins + 1/(h_out·r₃)]   (W/m·K)",
     "correlations.py: insulation_U", ["Incropera"],
     "Incropera Eq. 3.34, p. 136. k_ins = Alpha Temp-Mat (manufacturer data sheet #13412 Rev L, 2017), quadratic fit "
     "k = 0.039884 + 9.1244e-5·T + 1.4248e-7·T² [W/m·K], T = mean insulation temperature [°C] (24–371 °C data). "
     "h_out is an input."),
    
    ("Heat transfer", "Cell energy balance",
     "ṁ·cp·(T_out − T_in) = hA(T_w − T_m);  wall: q_heater + hA(T_m − T_w) + U(T_amb − T_w) = 0",
     "steady_state_solver.py: _cell, _march", ["Incropera"],
     "Steady first law, cell by cell (midpoint salt temperature): Incropera Eq. 8.34/8.37, pp. 528–529. "
     "Axial conduction in the salt neglected, as in Incropera Sec. 8.3.1, p. 528."),
    
    ("Heat transfer", "HX segment model",
     "Per segment: salt T_s, inner-wall T_w (geometric-mean radius node), sCO2 h_c and P_c.  "
     "Salt: C_s·dT_s/dt = ṁcp(T_up − T_s) − G_sw(T_s − T_w) − U_loss(T_s − T_amb);  "
     "wall: C_w·dT_w/dt = G_sw(T_s − T_w) − G_wc(T_w − T_c);  sCO2: M_c·dh_c/dt = ṁ_c(h_up − h_c) + G_wc(T_w − T_c)",
     "hx.py: TubeInTube._pass, rates", ["Incropera", "Bell2014"],
     "First-order upwind finite volume; G_sw = 1/(1/(h_s·πD_o·dx) + R_w/2), G_wc = 1/(R_w/2 + 1/(h_c·πD_i·dx)), "
     "R_w = ln(D_o/D_i)/(2πk_w·dx) (Incropera Eq. 3.33, p. 136), split in two halves at the wall node. "
     "Energy balances as Incropera Eq. 8.37, p. 529; axial conduction neglected (Incropera Sec. 8.3.1, p. 528). "
     "Steady state (d/dt = 0) solved in hx.py; counter-flow by shooting on the sCO2 outlet enthalpy. "
     "The transient form (with an outer-wall box) is in solver_transient.py: see the Transient table. Wall-to-bulk "
     "property-ratio factors as VDI G1 Eq. 40/41. U_loss = insulation conductance of the outer tube (0 if shell_loss=False)."),
    
    ("Hydraulics", "HX sCO2 pressure",
     "ΔP = f·(dx/d)·G²/(2ρ) + n_b·ζ_l·G²/(2ρ)·dx/L + G²(1/ρ_out − 1/ρ_in) + ρ·g·Δz per segment;  f = Churchill (straight tube);  marched from the set sCO2 outlet pressure",
     "hx.py: TubeInTube._pressure", ["Darby2017", "Idelchik1966", "Crane410"],
     "Churchill f: Darby & Chhabra Eq. 6.41; bend ζ_l: Idelchik Section VI; momentum terms from Crane Eq. 1-3 (Bernoulli with losses) written for a compressible flow. Quasi-steady (no dP/dt term). Coil friction factor (VDI G3 Eq. 14) available with coil_friction=True, off by default. Properties at the local pressure."),
    
    ("Heat transfer", "Coiled HX, sCO2 side",
     "Re_crit = 2300·[1 + 8.6·(d/D)^0.45];  Re ≤ Re_crit: Nu = 3.66 + 0.08·[1 + 0.8·(d/D)^0.9]·Re^m·Pr^⅓, m = 0.5 + 0.2903·(d/D)^0.194;  Re ≥ 2.2e4: Nu = (ξ/8)·Re·Pr/[1 + 12.7·(ξ/8)^½·(Pr^⅔ − 1)], ξ = 0.3164·Re^−0.25 + 0.03·(d/D)^½;  between: γ-interpolation;  HX: Nu = (1 − F)·Nu_tube + F·Nu_coil",
     "hx.py: TubeInTube._co2_h_f;  correlations.py: nusselt_coil", ["VDI2010"],
     "VDI Heat Atlas G3 Eq. 4 (p. 709), Eq. 12–14 (p. 710), Eq. 15–16 (p. 711); straight part Nu_tube from VDI G1. d/D = 9.40 mm / 228.6 mm. F = 0.81 (coil_extent='coil': all turns incl. the short straights between bends). sCO2 friction: straight tube (coil_friction=False). Switch: coil_correction."),
    
    ("Heat transfer", "Coiled HX, salt annulus",
     "Nu = Nu_annulus·[(1 − F) + F·Nu_coil(Re, Pr, D_h/D)/Nu_tube(Re, Pr)]",
     "hx.py: TubeInTube._salt_h, _gn_coil_ratio", ["VDI2010"],
     "ASSUMPTION: coil enhancement of an annulus taken on the hydraulic diameter, as the ratio VDI G3 / VDI G1 (no published correlation for coiled annuli). Switch: salt_coil_correction."),
    
    ("Hydraulics", "Coiled HX bends",
     "4 × 180° bends, R = 4.50 in:  salt annulus R/D_h = 7.3, sCO2 tube R/d = 12.2;  turning loss ζ_l from the bend correlation",
     "loop.py: HXCoil;  hx.py: TubeInTube._pressure;  correlations.py: bend_K", ["Idelchik1966"],
     "Heated length 2.585 m from the vendor transfer area (0.10 m² on the 0.5 in OD). sCO2: the four bend losses are spread evenly along the HX length."),
    
    ("Heat transfer", "HX performance",
     "LMTD = (ΔT₁ − ΔT₂)/ln(ΔT₁/ΔT₂);  UA = Q/LMTD;  ε = Q/Q_max",
     "hx.py: TubeInTube.summary", ["Incropera"], "Reported outputs, not used to solve."),
    
    ("Heat transfer", "Tank energy balance",
     "Q_tank = ṁ·cp·(T_tank − T_return)",
     "steady_state_solver.py: solve_steady", ["Incropera"], "Closes the loop energy balance (error printed ≈ 0 W)."),
    
    ("Heat transfer", "Tape heaters",
     "q' = P / L_covered (W/m), spread by length over the covered tube",
     "loop.py: LoopLayout.rebuild (TapeHeater)", [],
     "Model formulation; heater powers are inputs."),

    # ---------------- transient model (solver_transient.py) ----------------
    ("Transient", "Method of lines",
     "dy/dt = F(t, y);  y = all box temperatures (salt, walls) and sCO2 enthalpies;  "
     "space: 1-D finite volume, first-order upwind;  time: ODE solver",
     "solver_transient.py: LoopTransient.rhs, HXTransient.rhs", ["Schiesser1991", "Patankar1980"],
     "Same cells and segments as the steady model (185 pipe cells × 2 boxes + 208 HX segments × 4 boxes "
     "= 1202 ODEs). With dy/dt = 0 the equations are the steady equations (checked: rates < 1e-3 K/s)."),

    ("Transient", "Pipe cell (2 boxes)",
     "salt: C_s·dT_s/dt = ṁcp(T_up − T_s) − hA(T_s − T_w);  "
     "wall: C_w·dT_w/dt = hA(T_s − T_w) + f_tape·q_tape − U_ins·dx·(T_w − T_room);  C = ρ·cp·V",
     "solver_transient.py: LoopTransient.rhs, rhs_ref", ["Incropera", "Patankar1980"],
     "Unsteady form of the steady cell balance (Incropera Eq. 8.34/8.37). hA, U_ins and the properties "
     "are evaluated at the current temperatures. Axial conduction neglected, as in the steady model."),

    ("Transient", "HX segment (4 boxes)",
     "salt: C_s·dT_s/dt = ṁcp(T_up − T_s) − G_sw(T_s − T_w) − G_so(T_s − T_o);  "
     "inner wall: C_w·dT_w/dt = G_sw(T_s − T_w) − G_wc(T_w − T_c);  "
     "outer wall: C_o·dT_o/dt = G_so(T_s − T_o) − U_sh(T_o − T_room);  "
     "sCO2: M_c·dh_c/dt = ṁ_c(h_up − h_c) + G_wc(T_w − T_c),  T_c = T(h_c, P)",
     "solver_transient.py: HXTransient.block_rates, block_rates_ref", ["Incropera", "Bell2014"],
     "G_sw, G_wc as in the steady HX segment model. The steady salt-to-room conductance Ue is split at the "
     "outer-wall node: 1/G_so + 1/U_sh = 1/Ue, so the steady limit is exact. The sCO2 storage term "
     "M_c = ρ·A_c·dx (dynamic enthalpy) replaces the steady march; it keeps the Jacobian banded."),

    ("Transient", "sCO2 property table",
     "T, ρ, cp, μ, k = f(h, P): bilinear interpolation on a grid, Δh = 250 J/kg, 9 pressures",
     "solver_transient.py: CO2Table", ["Bell2014"],
     "Grid values from CoolProp (HEOS). Checked against CoolProp: max error 0.007 K in T, 0.51 % in cp "
     "(near the pseudo-critical point, 42.6 °C at 9.5 MPa)."),

    ("Transient", "Time integration (BDF)",
     "Implicit variable-order BDF/NDF (orders 1–5), variable step;  rtol = 1e-5, atol = 0.01 K "
     "(enthalpy atol scaled by 2000 J/kg·K), max step 2 s",
     "solver_transient.py: integrate, LoopTransient.run;  scipy.integrate.solve_ivp(method='BDF')",
     ["Shampine1997", "Virtanen2020"],
     "Implicit, because the system is stiff: salt in one HX segment responds in about 0.02 s, the walls "
     "and the tank in minutes. Checked against the exact one-box solution and against Radau."),

    ("Transient", "Cross-check (Radau)",
     "Implicit Runge–Kutta Radau IIA, order 5",
     "solver_transient.py: check_one_box(method='Radau')", ["Hairer1996", "Virtanen2020"],
     "Second, independent implicit method, used only for verification."),

    ("Transient", "Sparse Jacobian",
     "∂F/∂y by finite differences on the banded pattern (each box depends on itself, its upstream box "
     "and the boxes of the same segment)",
     "solver_transient.py: LoopTransient.jac_sparsity, HXTransient.jac_sparsity", ["Curtis1974", "Virtanen2020"],
     "Gives the same Jacobian as the full finite-difference matrix, with far fewer rhs calls."),

    ("Transient", "Salt flow (quasi-steady)",
     "ṁ(t) from the pump curve at the typed pump speed + buoyancy head at the current temperatures (same "
     "operating-point solve as the steady model), held for FLOW_UPDATE_S, then solved again. "
     "Option: ṁ(t) typed directly (SALT_FLOW_MODE = typed, like a flow controller)",
     "solver_transient.py: LoopTransient.update_flow, run (chunk)", ["Fei2021"],
     "ASSUMPTION: no fluid inertia (the salt flow settles in about 1 s, much faster than the thermal "
     "response). The steady pump curve is used during transients, as in Fei et al. (2021)."),

    ("Transient", "sCO2 pressure (quasi-steady)",
     "P(x, t) = P_setup(x) + ΔP(t);  ΔP = typed inlet pressure − set-up pressure",
     "solver_transient.py: HXTransient._h_in, films", [],
     "ASSUMPTION: the shape of the pressure profile along the HX does not change during the transient "
     "(the HX pressure drop is about 2 kPa of 9.5 MPa)."),

    ("Transient", "Model inputs (typed schedules)",
     "Pump speed (or salt flow), tank T, sCO2 flow, inlet T and pressure: lists of (time, value), "
     "straight lines between the points, last value held; the same time twice = a step (0.1 s ramp)",
     "solver_transient.py: manual_boundary, _schedule;  transient_inputs.py", [],
     "Model formulation. The rig data are not model inputs: they are used only to validate. "
     "rig_boundary (measured inputs, centred 60 s mean) is kept for a validation run."),

    ("Transient", "Set-up solve",
     "solve_steady at the set (largest) pump speed or salt flow and sCO2 flow of the schedules",
     "MSLoop_Transient Cell 8;  solver_transient.py: LoopTransient.__init__, HXTransient.__init__", [],
     "Builds the cells, the HX segments, the sCO2 pressure profile shape and the G_so/U_sh split. "
     "It is the start state only with INIT = steady."),

    ("Transient", "Initial state",
     "INIT = idle: pump off, loop empty above the tank salt surface (fill model); pipe walls at INIT_T_WALL, "
     "HX walls at INIT_T_WALL_HX, sCO2 standing at INIT_T_CO2;  INIT = steady: y(0) = set-up solution",
     "solver_transient.py: uniform_start, LoopTransient.start_idle, y0_steady", [],
     "ASSUMPTION: uniform starting temperatures per group (pipe walls, HX walls). The HX walls start at the "
     "sCO2 temperature: the HX has no heater (11/20: sCO2 outlet TC 42 °C, HX inlet TC 26 °C before the "
     "pump start). The steady start returns to the steady state after a 20 K disturbance (checked)."),

    ("Transient", "Filling (pump start)",
     "lifting: the salt column rises in the riser at Q from H_pump(Q, N) = (z_front − z_tank) + f·ΔH_loss(Q), "
     "and stops at z_tank + H_pump(0, N) (shut-off head);  filling (front past the highest point): "
     "front advances at Q/A, static head z_front − z_tank (siphon behind the front);  circulating: loop full",
     "solver_transient.py: LoopTransient.update_fill, _fill_flow", [],
     "ASSUMPTION: sharp front, filled behind it; salt arriving in an empty cell takes the front temperature; "
     "losses of the full loop scaled by the filled fraction f; cell resolution (5 cm). The steady pump curve "
     "is used, as for the running loop (Fei et al. 2021)."),

    ("Transient", "Draining (pump stop)",
     "when the pump can no longer keep the flow: the salt level in both legs falls from the highest point "
     "to the tank surface in DRAIN_S (linear); the riser drains through the pump, the return side out of "
     "the return outlet",
     "solver_transient.py: LoopTransient.update_fill (draining)", [],
     "ASSUMPTION: fixed drain time (drain hydraulics not modelled); no salt film left on the walls."),

    ("Transient", "Empty cells and dry TCs",
     "empty pipe cell: no salt-wall heat flow, the salt box is frozen;  empty HX segment: inner wall "
     "<-> sCO2 only, outer wall -> room only;  a TC in an empty cell reads the pipe wall",
     "solver_transient.py: LoopTransient.rhs, HXTransient.block_rates (full=), _tc_value, results", [],
     "ASSUMPTION: no heat transfer to the cover gas inside an empty pipe; a dry TC reads the wall."),

    ("Transient", "Tank level",
     "V_tank = M_salt/ρ(T_tank) − Σ V_full cells;  level from the tank geometry (half-ellipsoid dish + "
     "cylinder);  the pump-start static head uses this level",
     "solver_transient.py: LoopTransient._z_salt, tank_state;  loop.py: tank_volume_below, tank_level", [],
     "Model formulation. The 11/20 measured running level suggests the return side runs only partly full "
     "(about 40 %): not modelled yet (the loop is taken as full)."),

    ("Transient", "Tape heater set temperature",
     "f_tape = clip((T_set + band/2 − T_w)/band, 0, 1)  (full power below T_set − band/2, off above "
     "T_set + band/2)",
     "solver_transient.py: LoopTransient._tape_frac", [],
     "ASSUMPTION: proportional controller on the pipe wall temperature, in place of the rig controllers."),

    ("Transient", "Tank (option: mixed tank)",
     "M_tank·cp·dT_tank/dt = ṁ_ret·cp·(T_ret − T_tank) + Q_furnace(T_tank) − UA·(T_tank − T_room);  "
     "drained salt mixes in at its own temperature;  default: T_tank typed (TANK_MODEL = input)",
     "solver_transient.py: LoopTransient._tank_rate, _furnace_W, _mix_into_tank", [],
     "ASSUMPTION: one well-mixed box; furnace with a proportional band; furnace power and tank loss to "
     "be set from the rig (placeholders now)."),

    ("Transient", "Freeze margin",
     "T_surf = T_s − G_sw(T_s − T_w)/(h_s·πD_co·dx);  margin = min over x and t of (T_surf − T_freeze)",
     "solver_transient.py: HXTransient.films, LoopTransient.results", ["Incropera", "SerranoLopez2013"],
     "Salt-side surface of the inner tube (coldest surface the salt touches), only while the HX holds salt. "
     "T_freeze = 142 °C (HITEC). Freezing itself is not modelled: below T_freeze the results are not physical."),

    ("Transient", "Validation metrics",
     "e = T_model − T_meas;  RMSE = √(mean e²);  max |e|;  mean e;  "
     "calibration window before T_SPLIT, validation window after",
     "solver_transient.py: compare_metrics, measured_tc (validation run, separate)", ["Lappalainen2019"],
     "Measured TCs smoothed with a centred 10 s mean; model interpolated to the measurement times. "
     "Calibrate on one part of the data and validate on the other, as in Lappalainen et al. (2019)."),
]


# =====================================================================
#  PART 3 - PDF
# =====================================================================

def references_pdf(path="MS_Loop_references.pdf",
                   title="UCF Molten Salt Loop 1D Model — Equations and References"):
    """Write the equation list and the reference list to a PDF file.

    Arguments:
        path    The name of the PDF file.
        title   The title on the first page.

    The PDF has these parts:
        1. One table for each group in EQUATIONS.
        2. The reference list, on a new page.
    The function gives the full path of the PDF as the result.
    This function needs the reportlab package.
    """

    # ---- 3.1  Import the PDF tools ----------------------------------------
    # If reportlab is not installed, the function stops with a message.
    try:
        from reportlab.lib.pagesizes import letter, landscape
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import inch
        from reportlab.lib import colors
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
    except ImportError:
        raise ImportError("reportlab is not installed: run  %pip install reportlab  then restart the kernel")
    import matplotlib
    from xml.sax.saxutils import escape   # Changes "<", ">" and "&" into safe text for the PDF.

    # ---- 3.2  Fonts ----------------------------------------------------------
    # The standard PDF fonts cannot show Greek letters, subscripts and superscripts.
    # The DejaVu font can show them. Matplotlib includes this font.
    fdir = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
    pdfmetrics.registerFont(TTFont("DejaVu", os.path.join(fdir, "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVu-Bold", os.path.join(fdir, "DejaVuSans-Bold.ttf")))

    # ---- 3.3  Text styles ------------------------------------------------------
    ss = getSampleStyleSheet()
    H = ParagraphStyle("H", parent=ss["Title"], fontName="DejaVu-Bold",      # Title of the document
                       fontSize=15, leading=19)
    H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontName="DejaVu-Bold",  # Title of each table
                        fontSize=11.5, leading=15, spaceBefore=8, spaceAfter=4)
    B = ParagraphStyle("B", parent=ss["BodyText"], fontName="DejaVu",         # Usual text
                       fontSize=8.5, leading=11)
    C = ParagraphStyle("C", parent=B, fontSize=7.3, leading=9.2)              # Text in the table cells
    CB = ParagraphStyle("CB", parent=C, fontName="DejaVu-Bold")               # Bold text in the table cells

    # ---- 3.4  Page setup and first paragraph ----------------------------------
    # The pages are US letter size, in landscape orientation, with 0.5 in margins.
    doc = SimpleDocTemplate(path, pagesize=landscape(letter), leftMargin=0.5 * inch, rightMargin=0.5 * inch,
                            topMargin=0.5 * inch, bottomMargin=0.5 * inch, title=title)

    # "story" is the list of all the items in the PDF, in sequence.
    story = [Paragraph(escape(title), H),
             Paragraph(escape(f"Generated {datetime.date.today().isoformat()} from references.py. "
                              "Every equation, correlation and property in the model, where it is in the code, "
                              "and its source. Items marked ASSUMPTION have no published source yet."), B),
             Spacer(1, 6)]

    # ---- 3.5  Equation tables (one table for each group) ---------------------
    # Column widths, in inches: Item, Equation, Where in the code, Source, Notes.
    widths = [x * inch for x in (1.35, 3.2, 1.75, 0.75, 2.95)]

    # Find the groups in the sequence of their first occurrence in EQUATIONS.
    # dict.fromkeys() removes the duplicates and keeps the sequence.
    for grp in dict.fromkeys(e[0] for e in EQUATIONS):
        story.append(Paragraph(escape(grp), H2))

        # The first row is the header row.
        rows = [[Paragraph(h, CB) for h in ("Item", "Equation / value", "Where in the code", "Source", "Notes")]]

        # Add one row for each item in this group.
        for g, it, eq, wh, r, n in EQUATIONS:
            if g != grp:
                continue
            note = escape(n)
            # Show an ASSUMPTION note in red.
            if n.startswith("ASSUMPTION"):
                note = "<font color='#b22222'>" + note + "</font>"
            # If the item has no reference, show a dash.
            rows.append([Paragraph(escape(it), CB), Paragraph(escape(eq), C), Paragraph(escape(wh), C),
                         Paragraph(_refs(r) if r else "—", C), Paragraph(note, C)])

        # Table style: blue header row, grey grid, text at the top of each cell,
        # white and light grey rows in turn. repeatRows=1 shows the header row again on each new page.
        t = Table(rows, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e6eef6")),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9a9a9a")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f6f6f6")]),
            ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]))
        story.append(t)

    # ---- 3.6  Reference list (on a new page) ----------------------------------
    story += [PageBreak(), Paragraph("References", H2)]
    for k, (c, u) in REFERENCES.items():
        txt = f"[{_NUM[k]}]&nbsp;&nbsp;{escape(c)}"
        # If the reference has a DOI or URL, add it as a blue link.
        if u:
            txt += f" <link href='{escape(u)}' color='#1f4e9a'>{escape(u)}</link>"
        # Hanging indent: the number is at the left, and the text lines start 18 points to the right.
        story.append(Paragraph(txt, ParagraphStyle("R", parent=B, leftIndent=18, firstLineIndent=-18,
                                                   spaceAfter=4)))

    # ---- 3.7  Footer on each page -----------------------------------------------
    # The page number is at the bottom right. The file name is at the bottom left.
    def _footer(canv, d):
        canv.saveState()
        canv.setFont("DejaVu", 7)
        canv.drawRightString(d.pagesize[0] - 0.5 * inch, 0.3 * inch, f"Page {d.page}")
        canv.drawString(0.5 * inch, 0.3 * inch, "UCF MS Loop model — references.py")
        canv.restoreState()

    # ---- 3.8  Make the PDF -------------------------------------------------------
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    print(f"Saved: {os.path.abspath(path)}")
    return os.path.abspath(path)