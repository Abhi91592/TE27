"""
pump.py
=======
This file contains the model of the centrifugal pump of the UCF molten salt loop.
A variable frequency drive (VFD) controls the pump speed.

You give the datasheet points and the VFD limits. Then the model does these tasks:
    - It fits a quadratic head curve at the reference speed.
    - It uses the affinity laws to find the curve at other speeds
      (Q ~ N, H ~ N², P ~ N³).
    - It fits the efficiency and calculates the shaft power.
    - It changes the VFD frequency (Hz) into the pump speed (rpm), and the opposite.
    - It makes sure that a frequency is in the VFD range.

Use in the notebook (Cell 5):
    pump = Pump.from_datasheet(PUMP_DATA, rpm_ref=3450, eff_rpm=2800,
                               rated_hz=60, rated_rpm=3450, max_hz=66.5)
    pump.head(Q_m3s, hz=45)          # Head [m] at the flow Q [m³/s] and 45 Hz.

Contents of the class Pump:
    Part 1  Make the pump model      __init__, from_datasheet
    Part 2  VFD                      hz_to_rpm, rpm_to_hz, check_hz, _N
    Part 3  Calculations (SI units)  head, efficiency, shaft_power, shutoff_head,
                                     Q_end, hz_for_shutoff_head
    Part 4  Reports                  check_fit, summary, plot
"""

import numpy as np
import pandas as pd

from common import G, GPM, FT, HP, LPM


class Pump:
    """A centrifugal pump. The data comes from the datasheet. A VFD controls the speed.

    Head curve at the reference speed N0 (fitted to the datasheet):
        H = a + b·Q + c·Q²
    Head curve at a different speed N (affinity laws, s = N/N0):
        H = a·s² + b·s·Q + c·Q·|Q|
    Efficiency:
        The efficiency is a function of Q/s.
        Thus, two speeds have the same efficiency at the same value of Q/s.
    Units in the model:
        Q in m³/s, H in m, N in rpm.
    """

    # =================================================================
    #  PART 1 - MAKE THE PUMP MODEL
    # =================================================================

    def __init__(self, Q_gpm, H_ft, rpm_ref, eff_Q_gpm=None, eff_pct=None, eff_rpm=None,
                 rated_hz=60.0, rated_rpm=None, max_hz=60.0, min_hz=0.0, Q_max_gpm=None):
        """Make the pump model from datasheet points.

        Arguments:
            Q_gpm, H_ft   The datasheet flow [US gpm] and head [ft] at the reference speed.
            rpm_ref       The reference speed N0 of the head curve [rpm].
            eff_Q_gpm     The datasheet flow points of the efficiency curve [US gpm].
            eff_pct       The datasheet efficiency at these points [%].
            eff_rpm       The speed of the efficiency curve [rpm].
                          If you do not give it, the model uses rpm_ref.
            rated_hz      The VFD frequency at the rated speed [Hz].
            rated_rpm     The pump speed at rated_hz [rpm].
                          If you do not give it, the model uses rpm_ref.
            max_hz        The highest permitted VFD frequency [Hz].
            min_hz        The lowest permitted VFD frequency [Hz].
            Q_max_gpm     The flow at the end of the datasheet curve [US gpm].
                          If you do not give it, the model uses the largest datasheet flow.
        """

        # ---- 1.1  Head curve at the reference speed ----------------------
        # Change the datasheet units into SI units.
        Q = np.asarray(Q_gpm, float) * GPM
        H = np.asarray(H_ft, float) * FT

        # Fit H = a + b·Q + c·Q² (least squares).
        # np.polyfit gives the coefficients from the highest power to the lowest: c, b, a.
        self.c, self.b, self.a = np.polyfit(Q, H, 2)
        self.N0 = float(rpm_ref)

        # The end of the datasheet curve at N0 [m³/s].
        # Do not use the curve at flows above this value.
        self.Q_max = (Q_max_gpm or max(Q_gpm)) * GPM

        # ---- 1.2  VFD data -------------------------------------------------
        self.rated_hz = float(rated_hz)
        self.rated_rpm = float(rated_rpm or rpm_ref)
        self.max_hz = float(max_hz)
        self.min_hz = float(min_hz)

        # ---- 1.3  Efficiency curve -------------------------------------------
        # If there is no efficiency data, eff_fit stays None.
        # Then efficiency() gives NaN and shaft_power() also gives NaN.
        self.eff_fit = None
        if eff_pct is not None:
            # The efficiency points can be at a different speed (eff_rpm).
            # Divide each flow by s. This moves each point to the reference speed N0.
            s = (eff_rpm or rpm_ref) / self.N0
            Qe = np.asarray(eff_Q_gpm, float) * GPM / s

            # Fit a cubic curve of efficiency (0–1) against the flow at N0.
            self.eff_fit = np.polyfit(Qe, np.asarray(eff_pct, float) / 100, 3)

        # ---- 1.4  Datasheet storage ----------------------------------------------
        # from_datasheet() keeps all the datasheet points here.
        # check_fit() and plot() use them.
        self._data = None

    @classmethod
    def from_datasheet(cls, data, rpm_ref, eff_rpm=None, **vfd):
        """Make the pump model from a datasheet dictionary.

        The dictionary has one item for each datasheet speed [rpm]:
            {3450: {"gpm": [...], "ft": [...]},
             2800: {"gpm": [...], "ft": [...], "eff": [...]}}
        Each speed can also have "hp_sg1.77": the shaft power [hp] at SG = 1.77.
        An entry may leave out "ft" if it only gives efficiency/power data (used for eff_rpm only).

        The model fits the head curve at rpm_ref.
        The model fits the efficiency curve at eff_rpm.
        **vfd gives the VFD data to __init__ (for example, rated_hz=60, max_hz=66.5).
        """
        eff_rpm = eff_rpm or rpm_ref

        # Use the efficiency points only if the eff_rpm item has "eff" data.
        eff_Q = data[eff_rpm].get("gpm") if "eff" in data[eff_rpm] else None

        p = cls(data[rpm_ref]["gpm"], data[rpm_ref]["ft"], rpm_ref,
                eff_Q_gpm=eff_Q, eff_pct=data[eff_rpm].get("eff"), eff_rpm=eff_rpm, **vfd)

        # Keep all the datasheet points for check_fit() and plot().
        p._data = data
        return p

    # =================================================================
    #  PART 2 - VFD
    # =================================================================
    # The pump speed is proportional to the VFD frequency:
    #     N = rated_rpm · hz / rated_hz

    def hz_to_rpm(self, hz):
        """Change the VFD frequency [Hz] into the pump speed [rpm]."""
        return self.rated_rpm * np.asarray(hz, float) / self.rated_hz

    def rpm_to_hz(self, rpm):
        """Change the pump speed [rpm] into the VFD frequency [Hz]."""
        return self.rated_hz * np.asarray(rpm, float) / self.rated_rpm

    def check_hz(self, hz):
        """Make sure that hz is in the VFD range.

        If hz is not between min_hz and max_hz, the function stops with a ValueError.
        Note: the other functions in this class do not use check_hz.
        Use it before you set a frequency.
        """
        if not self.min_hz <= hz <= self.max_hz:
            raise ValueError(f"{hz} Hz is outside the VFD range {self.min_hz}–{self.max_hz} Hz")

    def _N(self, N=None, hz=None):
        """Find the pump speed [rpm] from the arguments.

        If you give hz, the function uses hz. It does not use N.
        If you give only N, the function uses N.
        If you give neither, the function uses the reference speed N0.
        """
        if hz is not None:
            return float(self.hz_to_rpm(hz))
        return self.N0 if N is None else float(N)

    # =================================================================
    #  PART 3 - CALCULATIONS (SI UNITS)
    # =================================================================
    # Each function accepts the speed as N [rpm] or as hz [Hz].

    def head(self, Q, N=None, hz=None):
        """Calculate the pump head [m] at the flow Q [m³/s].

        H = a·s² + b·s·Q + c·Q·|Q|,  s = N/N0
        The term Q·|Q| keeps the correct sign if the flow is negative.
        """
        s = self._N(N, hz) / self.N0
        Q = np.asarray(Q, float)
        return self.a * s * s + self.b * s * Q + self.c * Q * np.abs(Q)

    def efficiency(self, Q, N=None, hz=None):
        """Calculate the pump efficiency (0–1) at the flow Q [m³/s].

        The function divides Q by s. This moves the point to the reference speed.
        Then it uses the efficiency fit.
        The result is always between 0.001 and 1. This prevents a division by zero
        in shaft_power().
        If there is no efficiency data, the result is NaN.
        """
        if self.eff_fit is None:
            return np.nan
        s = self._N(N, hz) / self.N0
        Q_ref = np.asarray(Q, float) / max(s, 1e-9)     # max() prevents a division by zero at s = 0.
        return np.clip(np.polyval(self.eff_fit, Q_ref), 1e-3, 1.0)

    def shaft_power(self, Q, rho, N=None, hz=None):
        """Calculate the shaft power [W] at the flow Q [m³/s].

        P = ρ·g·Q·H / η
        rho is the fluid density [kg/m³].
        """
        return rho * G * Q * self.head(Q, N, hz) / self.efficiency(Q, N, hz)

    def shutoff_head(self, N=None, hz=None):
        """Calculate the head at zero flow [m].

        This is the maximum height that the pump can lift the fluid at this speed.
        """
        return float(self.head(0.0, N, hz))

    def Q_end(self, N=None, hz=None):
        """Calculate the flow at the end of the datasheet curve at this speed [m³/s].

        The end of the curve moves with the speed (affinity law Q ~ N).
        """
        return self.Q_max * self._N(N, hz) / self.N0

    def hz_for_shutoff_head(self, H_m):
        """Find the lowest VFD frequency [Hz] that gives a shut-off head of H_m [m].

        Use this function to find the frequency that fills the loop.
        The shut-off head is proportional to hz², thus:
            hz = rated_hz · sqrt(H_m / shut-off head at rated_hz)
        If H_m is 0 or less, the result is 0 Hz.
        Note: the function does not compare the result with max_hz.
        """
        if H_m <= 0:
            return 0.0
        return self.rated_hz * np.sqrt(H_m / self.head(0.0, self.rated_rpm))

    # =================================================================
    #  PART 4 - REPORTS (SI UNITS)
    # =================================================================

    def check_fit(self, sg_power=1.77):
        """Compare the fitted curve with each datasheet point.

        The result is a DataFrame in SI units, with one row for each datasheet point.
        Each row has the datasheet head, the fitted head and the head error [%].
        If the datasheet has shaft power data at SG = sg_power, the row also has
        the datasheet power and the model power.
        This function needs the datasheet. Use Pump.from_datasheet() to make the pump.
        """
        if self._data is None:
            raise ValueError("No datasheet stored (use Pump.from_datasheet).")

        rows = []
        key = f"hp_sg{sg_power}"     # The name of the power data. Example: "hp_sg1.77".

        # Do the check at each datasheet speed and at each point.
        for rpm, d in self._data.items():
            if "ft" not in d:            # efficiency/power-only entry (no head data)
                continue
            for i, (q, h) in enumerate(zip(d["gpm"], d["ft"])):
                Q = q * GPM
                r = {"rpm": rpm,
                     "flow [L/min]": Q / LPM,
                     "datasheet head [m]": h * FT,
                     "fit head [m]": float(self.head(Q, N=rpm))}
                r["head error [%]"] = (100 * (r["fit head [m]"] - r["datasheet head [m]"])
                                       / r["datasheet head [m]"])

                # Compare the power only at flows above zero.
                # The fluid density is 1000 · SG [kg/m³].
                if key in d and q > 0:
                    r["datasheet power [W]"] = d[key][i] * HP
                    r["model power [W]"] = float(self.shaft_power(Q, 1000.0 * sg_power, N=rpm))
                rows.append(r)

        return pd.DataFrame(rows)

    def summary(self, hz_list=None, rho=1860.0):
        """Make a table of the pump performance at different VFD frequencies.

        For each frequency, the table gives the speed, the shut-off head,
        the flow at the end of the curve and the shaft power at that flow.
        rho is the fluid density [kg/m³]. The default value 1860 kg/m³ is
        HITEC salt at approximately 300 °C.
        """
        hz_list = hz_list or [20, 30, 40, 50, self.rated_hz, self.max_hz]
        rows = []
        for hz in hz_list:
            q_end = self.Q_end(hz=hz)
            rows.append({"VFD [Hz]": hz,
                         "speed [rpm]": float(self.hz_to_rpm(hz)),
                         "shut-off head [m]": self.shutoff_head(hz=hz),
                         "curve end [L/min]": q_end / LPM,
                         "power at curve end [W]": float(self.shaft_power(q_end, rho, hz=hz))})
        return pd.DataFrame(rows)

    def plot(self, hz_list=None, design_lpm_m=None):
        """Plot the head curves at different VFD frequencies.

        The black dots are the datasheet points.
        design_lpm_m is an optional design point (flow [L/min], head [m]).
        The plot shows it as a red star.
        """
        import matplotlib.pyplot as plt
        hz_list = hz_list or [30, 45, self.rated_hz, self.max_hz]
        fig, ax = plt.subplots(figsize=(8, 5))

        # Draw one curve for each frequency, from zero flow to the end of the curve.
        for hz in hz_list:
            q = np.linspace(0, self.Q_end(hz=hz), 100)
            ax.plot(q / LPM, self.head(q, hz=hz),
                    label=f"{hz:g} Hz ({float(self.hz_to_rpm(hz)):.0f} rpm)")

        # Draw the datasheet points.
        if self._data:
            for rpm, d in self._data.items():
                if "ft" in d:
                    ax.plot(np.asarray(d["gpm"]) * GPM / LPM, np.asarray(d["ft"]) * FT, "ko", ms=4)

        # Draw the design point.
        if design_lpm_m:
            ax.plot(*design_lpm_m, "r*", ms=12,
                    label=f"design {design_lpm_m[0]:.1f} L/min / {design_lpm_m[1]:.2f} m")

        ax.set_xlabel("flow [L/min]")
        ax.set_ylabel("head [m of fluid]")
        ax.grid(alpha=0.3)
        ax.legend()
        ax.set_title("Pump curves (dots = datasheet)")
        plt.show()