"""
properties.py
=============
All thermophysical properties for the UCF molten salt loop.
No other file computes a property: the solver, HX and pressure code only call these.

    HitecSalt        HITEC salt          rho, mu, cp, k, h, Pr     (T in °C)
    SS316L           tube wall           rho, k, cp                (T in °C)
    SCO2(P_MPa)      supercritical CO2   rho, mu, cp, k, h, Pr     (T in °C, fixed pressure)
                                         + h_TP, state_hP  (single-point calls at any pressure, for the HX)
    property_tables()                    check tables (returns DataFrames; the notebook shows them)

Units: T in °C everywhere (converted to kelvin inside), SI for everything else.

Usage:
    from properties import HitecSalt, SS316L, SCO2
    HitecSalt.rho(300.0)          # density at 300 °C  [kg/m³]
    co2 = SCO2(P_MPa=20)          # sCO2 at 20 MPa
    co2.cp(150.0)                 # [J/kg-K]
"""

import warnings
import numpy as np
import pandas as pd


# =============================================================
#  Salt: HITEC
# =============================================================
class HitecSalt:
    """HITEC salt, 7 / 53 / 40 wt% NaNO3 / KNO3 / NaNO2  (= 7 / 49 / 44 mol% NaNO3 / NaNO2 / KNO3).
      density      : SAM-NREL 2012,          valid 448–773 K, ±0.09%
      viscosity    : Yang & Garimella 2010,  valid 525–773 K, ±3.65%
      conductivity : constant 0.48 W/m-K,                     ±4.36%
      cp           : constant 1560 J/kg-K,                    ±2.45%
    """

    name = "HITEC (7 / 53 / 40 wt% NaNO3 / KNO3 / NaNO2)"
    T_MIN, T_MAX = 252.0, 500.0   # °C, range where both the density and viscosity fits are valid
    T_FREEZE = 142.0              # °C, melting point
    CP = 1560.0                   # J/kg-K
    K = 0.48                      # W/m-K

    @staticmethod
    def rho(T):
        """Density [kg/m³]."""
        return 2279.799 - 0.7324 * (np.asarray(T, float) + 273.15)

    @staticmethod
    def mu(T):
        """Dynamic viscosity [Pa·s]."""
        # Table 2 polynomial (same as the CFD); T in K. Fit valid from about 252 °C (V1 at ~230 °C:
        # slight extrapolation). Old exponential form: np.exp(-4.343 - 2.0143*(np.log(T_K - 273.0) - 5.011))
        T_K = np.asarray(T, float) + 273.15
        return (0.1940565 - 1.015192e-3 * T_K + 2.050742e-6 * T_K**2
                - 1.872964e-9 * T_K**3 + 6.485807e-13 * T_K**4)

    @staticmethod
    def cp(T):
        """Specific heat [J/kg-K], constant."""
        return np.full_like(np.asarray(T, float), HitecSalt.CP)

    @staticmethod
    def k(T):
        """Thermal conductivity [W/m-K], constant."""
        return np.full_like(np.asarray(T, float), HitecSalt.K)

    @staticmethod
    def h(T):
        """Specific enthalpy [J/kg] relative to 0 °C (constant cp, so h = cp·T)."""
        return HitecSalt.CP * np.asarray(T, float)

    @staticmethod
    def Pr(T):
        """Prandtl number [-]."""
        return HitecSalt.cp(T) * HitecSalt.mu(T) / HitecSalt.k(T)


# =============================================================
#  Wall: SS316L
# =============================================================
class SS316L:
    """Stainless steel 316L.
      rho = 8085 kg/m³ (constant)
      k   = 9.248 + 0.01571·T_K   W/m-K
      cp  = 459.02 + 0.1328·T_K   J/kg-K
    """

    name = "SS316L"
    RHO = 8085.0   # kg/m³

    @staticmethod
    def rho(T):
        """Density [kg/m³], constant."""
        return np.full_like(np.asarray(T, float), SS316L.RHO)

    @staticmethod
    def k(T):
        """Thermal conductivity [W/m-K]."""
        return 9.248 + 0.01571 * (np.asarray(T, float) + 273.15)

    @staticmethod
    def cp(T):
        """Specific heat [J/kg-K]."""
        return 459.02 + 0.1328 * (np.asarray(T, float) + 273.15)


# =============================================================
#  Secondary fluid: supercritical CO2 (CoolProp, Span-Wagner)
# =============================================================
# Optional property table (co2_table.py). When it is set, h_TP and state_hP read from the table;
# points outside the table still use CoolProp. Set it with co2_table.load_or_build_co2_table (Cell 1).
# Note: if you edit this file, autoreload sets _CO2_TABLE back to None: run Cell 1 again.
_CO2_TABLE = None


def use_co2_table(table):
    """Use this sCO2 table (co2_table.SCO2Table) for h_TP and state_hP. None = CoolProp only."""
    global _CO2_TABLE
    _CO2_TABLE = table


class SCO2:
    """Supercritical CO2 at a fixed pressure, from CoolProp (HEOS backend, Span-Wagner EOS).
    One object per pressure:  co2 = SCO2(P_MPa=20)

    Array calls (for tables):   rho, mu, cp, k, h, Pr        T in °C, scalar or array
    Single-point calls (HX):    h_TP(T, P), state_hP(h, P)   (the HX tracks CO2 by enthalpy and pressure)
    """

    name = "supercritical CO2 (CoolProp)"

    def __init__(self, P_MPa=20.0):
        try:
            import CoolProp.CoolProp as CP
        except ImportError as e:
            raise ImportError("CoolProp is not installed: run  %pip install CoolProp  "
                              "and restart the kernel") from e
        self._CP = CP
        self._s = CP.AbstractState("HEOS", "CO2")
        self.P = float(P_MPa) * 1e6                       # Pa
        self.T_CRIT = self._s.T_critical() - 273.15       # 30.98 °C
        self.P_CRIT = self._s.p_critical()                # 7.377 MPa
        if self.P <= self.P_CRIT:
            warnings.warn(f"P = {self.P/1e6:.2f} MPa is below the critical pressure "
                          f"({self.P_CRIT/1e6:.2f} MPa): CO2 is not supercritical")

    # ---- CoolProp state at one temperature (at the object's pressure) ----
    def _at(self, T):
        self._s.update(self._CP.PT_INPUTS, self.P, float(T) + 273.15)
        return self._s

    # ---- arrays (tables, plots) ----
    def _vec(self, get, T):
        T = np.asarray(T, float)
        out = np.array([get(self._at(t)) for t in T.ravel()])
        return out.reshape(T.shape) if T.ndim else float(out[0])

    def rho(self, T):
        """Density [kg/m³]."""
        return self._vec(lambda s: s.rhomass(), T)

    def cp(self, T):
        """Specific heat [J/kg-K]."""
        return self._vec(lambda s: s.cpmass(), T)

    def mu(self, T):
        """Dynamic viscosity [Pa·s]."""
        return self._vec(lambda s: s.viscosity(), T)

    def k(self, T):
        """Thermal conductivity [W/m-K]."""
        return self._vec(lambda s: s.conductivity(), T)

    def h(self, T):
        """Specific enthalpy [J/kg] (CoolProp reference state)."""
        return self._vec(lambda s: s.hmass(), T)

    def Pr(self, T):
        """Prandtl number [-]."""
        return self._vec(lambda s: s.cpmass() * s.viscosity() / s.conductivity(), T)

    # ---- any pressure (the HX tracks sCO2 by enthalpy AND local pressure) ----
    def h_TP(self, T, P):
        """Specific enthalpy [J/kg] at T [°C] and P [Pa]. From the table if it is set (see use_co2_table)."""
        if _CO2_TABLE is not None:
            v = _CO2_TABLE.h_TP(T, P)
            if v is not None:
                return v
        self._s.update(self._CP.PT_INPUTS, float(P), float(T) + 273.15)
        return self._s.hmass()

    def state_hP(self, h, P):
        """(T [°C], rho [kg/m³], cp [J/kg-K], mu [Pa·s], k [W/m-K]) at enthalpy h [J/kg] and P [Pa].
        From the table if it is set (see use_co2_table)."""
        if _CO2_TABLE is not None:
            v = _CO2_TABLE.state_hP(h, P)
            if v is not None:
                return v
        s = self._s
        s.update(self._CP.HmassP_INPUTS, float(h), float(P))
        return s.T() - 273.15, s.rhomass(), s.cpmass(), s.viscosity(), s.conductivity()


# =============================================================
#  Check tables
# =============================================================
def property_tables(P_co2_MPa=20.0):
    """Property tables for each material. Returns {title: DataFrame}; the notebook displays them."""
    out = {}

    T = np.linspace(260, 500, 7)
    out["HITEC salt"] = pd.DataFrame({
        "T [°C]": T, "rho [kg/m³]": HitecSalt.rho(T), "cp [J/kg-K]": HitecSalt.cp(T),
        "mu [mPa·s]": 1e3 * HitecSalt.mu(T), "k [W/m-K]": HitecSalt.k(T), "Pr [-]": HitecSalt.Pr(T)}).round(3)

    T = np.array([25, 100, 200, 300, 400, 500, 600.0])
    out["SS316L"] = pd.DataFrame({
        "T [°C]": T, "rho [kg/m³]": SS316L.rho(T), "k [W/m-K]": SS316L.k(T),
        "cp [J/kg-K]": SS316L.cp(T)}).round(3)

    try:
        co2 = SCO2(P_co2_MPa)
        T = np.array([50, 100, 150, 200, 300, 400, 500.0])
        out[f"sCO2 at {P_co2_MPa:g} MPa (critical point {co2.T_CRIT:.2f} °C, {co2.P_CRIT/1e6:.3f} MPa)"] = \
            pd.DataFrame({"T [°C]": T, "rho [kg/m³]": co2.rho(T), "cp [J/kg-K]": co2.cp(T),
                          "mu [µPa·s]": 1e6 * co2.mu(T), "k [W/m-K]": co2.k(T),
                          "Pr [-]": co2.Pr(T), "h [kJ/kg]": co2.h(T) / 1e3}).round(3)
    except ImportError:
        pass
    return out


if __name__ == "__main__":
    for title, df in property_tables().items():
        print(f"\n{title}\n{df.to_string(index=False)}")