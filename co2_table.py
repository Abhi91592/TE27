"""
co2_table.py
============
sCO2 property table: CoolProp is called once to fill a fine (temperature, pressure) grid.
After that, the model reads all sCO2 properties from the table (fast interpolation, no CoolProp).

    from co2_table import load_or_build_co2_table
    CO2_TABLE = load_or_build_co2_table("sco2_table.npz")      # Cell 1

First run:  builds the table with CoolProp (parallel, on all free cores) and saves it as a .npz file.
Later runs: loads the .npz file (about 1 s).
After this call, properties.SCO2.h_TP and SCO2.state_hP read from the table. Points outside the table
(for example below the critical temperature) still go to CoolProp, so nothing changes there.

Grid (default):
    T  31.0 to 600 °C,   step 0.1 K     (5,691 values; critical temperature 30.98 °C)
    P  73.8 to 200 bar,  step 0.05 bar  (2,525 values; critical pressure 73.77 bar)
    14.4 million points, each with h, rho, cp, mu, k (CoolProp HEOS, Span-Wagner).

How a value is read:
    h(T, P)        bilinear interpolation on the grid.
    state(h, P)    the HX tracks sCO2 by enthalpy. At a fixed P, h rises with T (supercritical), so the
                   code finds the two grid temperatures on each side of h on the two nearest pressure rows,
                   interpolates on each row, then between the two rows.

The .npz file is large (about 350 MB for the default grid). Do not push it to GitHub (add it to .gitignore).
to_excel() writes a coarse copy (default 1 K x 1 bar) to look at the numbers. The model does not read it.

Contents:
    Part 1  Build (CoolProp, parallel)    _rows, build_co2_table
    Part 2  Table                         SCO2Table: h_TP, state_hP, check, to_excel, save, load
    Part 3  Public function               load_or_build_co2_table
"""

import os
import time
import numpy as np

T_MIN_C, T_MAX_C, DT_K = 31.0, 600.0, 0.1
P_MIN_BAR, P_MAX_BAR, DP_BAR = 73.8, 200.0, 0.05


# =====================================================================
#  PART 1 - BUILD THE TABLE WITH COOLPROP
# =====================================================================
def _rows(P_list, T_K):
    """CoolProp values on some pressure rows. Runs in a worker process (must be a module function)."""
    import CoolProp.CoolProp as CP
    s = CP.AbstractState("HEOS", "CO2")
    out = np.full((5, len(P_list), len(T_K)), np.nan)
    for j, P in enumerate(P_list):
        for i, T in enumerate(T_K):
            try:
                s.update(CP.PT_INPUTS, float(P), float(T))
                out[:, j, i] = (s.hmass(), s.rhomass(), s.cpmass(), s.viscosity(), s.conductivity())
            except ValueError:
                pass
    return out


def build_co2_table(T_min=T_MIN_C, T_max=T_MAX_C, dT=DT_K, P_min_bar=P_MIN_BAR, P_max_bar=P_MAX_BAR,
                    dP_bar=DP_BAR, workers=None, verbose=True):
    """Fill the table with CoolProp. workers = number of processes (default: all cores but 2)."""
    nT = int(round((T_max - T_min) / dT)) + 1
    nP = int(round((P_max_bar - P_min_bar) / dP_bar)) + 1
    T_K = T_min + 273.15 + dT * np.arange(nT)
    P = (P_min_bar + dP_bar * np.arange(nP)) * 1e5
    # Default: all logical cores but 2, at most 32 (more gives little: each process must start CoolProp).
    # Windows allows at most 61 worker processes in one pool.
    workers = min(32, (os.cpu_count() or 1) - 2) if workers is None else int(workers)
    workers = max(1, min(workers, 61 if os.name == "nt" else workers))
    if verbose:
        print(f"Building sCO2 table: {nT} temperatures x {nP} pressures = {nT * nP / 1e6:.1f} M points, "
              f"{workers} processes ...", flush=True)
    t0 = time.perf_counter()
    chunks = np.array_split(np.arange(nP), min(nP, 4 * workers))
    data = np.empty((5, nP, nT))
    if workers > 1:
        try:
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(max_workers=workers) as ex:
                futs = [(c, ex.submit(_rows, P[c], T_K)) for c in chunks]
                for c, f in futs:
                    data[:, c, :] = f.result()
        except Exception as e:                       # e.g. no process pool available: build in this process
            if verbose:
                print(f"  parallel build failed ({type(e).__name__}: {e}); building in one process")
            workers = 1
    if workers == 1:
        for c in chunks:
            data[:, c, :] = _rows(P[c], T_K)
    if verbose:
        print(f"  done in {time.perf_counter() - t0:.0f} s", flush=True)
    return SCO2Table(T_min, dT, P_min_bar * 1e5, dP_bar * 1e5, *data)


# =====================================================================
#  PART 2 - THE TABLE
# =====================================================================
class SCO2Table:
    """sCO2 properties on a uniform (T, P) grid. Rows = pressures, columns = temperatures.

    h_TP(T [°C], P [Pa])     -> h [J/kg], or None if outside the table
    state_hP(h [J/kg], P [Pa]) -> (T [°C], rho, cp, mu, k), or None if outside the table
    Same units and order as properties.SCO2.
    """

    def __init__(self, T0_C, dT, P0_Pa, dP_Pa, h, rho, cp, mu, k):
        self.T0, self.dT, self.P0, self.dP = float(T0_C), float(dT), float(P0_Pa), float(dP_Pa)
        self.h = np.ascontiguousarray(h, dtype=np.float64)
        self.props = np.ascontiguousarray(np.stack([rho, cp, mu, k]), dtype=np.float32)
        self.nP, self.nT = self.h.shape
        if not np.all(np.isfinite(self.h)):
            raise ValueError("table has missing CoolProp points")
        if np.any(np.diff(self.h, axis=1) <= 0):
            raise ValueError("h does not rise with T on every row: table cannot be inverted")
        self.T1 = self.T0 + self.dT * (self.nT - 1)
        self.P1 = self.P0 + self.dP * (self.nP - 1)
        self.h_row_min, self.h_row_max = self.h[:, 0], self.h[:, -1]

    def __repr__(self):
        return (f"SCO2Table(T {self.T0:g} to {self.T1:g} °C step {self.dT:g} K, "
                f"P {self.P0 / 1e5:g} to {self.P1 / 1e5:g} bar step {self.dP / 1e5:g} bar, "
                f"{self.nT * self.nP / 1e6:.1f} M points)")

    # ---- pressure row index ----
    def _jP(self, P):
        y = (P - self.P0) / self.dP
        j = min(max(int(y), 0), self.nP - 2)
        return j, y - j

    # ---- h(T, P) ----
    def h_TP(self, T, P):
        T, P = float(T), float(P)
        if not (self.T0 <= T <= self.T1 and self.P0 <= P <= self.P1):
            return None
        x = (T - self.T0) / self.dT
        i = min(int(x), self.nT - 2)
        fx = x - i
        j, fy = self._jP(P)
        h = self.h
        return ((1 - fy) * ((1 - fx) * h[j, i] + fx * h[j, i + 1])
                + fy * ((1 - fx) * h[j + 1, i] + fx * h[j + 1, i + 1]))

    # ---- state(h, P) ----
    def _on_row(self, j, hq):
        """T and properties where h = hq on pressure row j (linear between the two grid temperatures)."""
        hr = self.h[j]
        i = int(np.searchsorted(hr, hq)) - 1
        i = min(max(i, 0), self.nT - 2)
        fx = (hq - hr[i]) / (hr[i + 1] - hr[i])
        p = self.props[:, j, i:i + 2]
        return self.T0 + (i + fx) * self.dT, (1 - fx) * p[:, 0] + fx * p[:, 1]

    def state_hP(self, h, P):
        h, P = float(h), float(P)
        if not (self.P0 <= P <= self.P1):
            return None
        j, fy = self._jP(P)
        # h must be inside both rows (otherwise the point is outside the table: use CoolProp)
        if not (max(self.h_row_min[j], self.h_row_min[j + 1]) <= h <= min(self.h_row_max[j], self.h_row_max[j + 1])):
            return None
        Ta, pa = self._on_row(j, h)
        Tb, pb = self._on_row(j + 1, h)
        T = (1 - fy) * Ta + fy * Tb
        rho, cp, mu, k = (1 - fy) * pa + fy * pb
        return T, float(rho), float(cp), float(mu), float(k)

    # ---- accuracy check against CoolProp ----
    def check(self, n=3000, T_range=None, P_range=None, seed=1, verbose=True):
        """Random points: compare state_hP with CoolProp. Gives the max errors (T in K, others in %)."""
        import CoolProp.CoolProp as CP
        s = CP.AbstractState("HEOS", "CO2")
        rng = np.random.default_rng(seed)
        Tlo, Thi = T_range or (self.T0, self.T1)
        Plo, Phi = P_range or (self.P0, self.P1)
        err = {"T [K]": [], "rho [%]": [], "cp [%]": [], "mu [%]": [], "k [%]": []}
        for _ in range(n):
            T, P = rng.uniform(Tlo, Thi), rng.uniform(Plo, Phi)
            s.update(CP.PT_INPUTS, P, T + 273.15)
            ref = (T, s.rhomass(), s.cpmass(), s.viscosity(), s.conductivity())
            st = self.state_hP(s.hmass(), P)
            if st is None:
                continue
            err["T [K]"].append(abs(st[0] - ref[0]))
            for key, a, b in zip(list(err)[1:], st[1:], ref[1:]):
                err[key].append(100 * abs(a - b) / abs(b))
        out = {k: float(np.max(v)) for k, v in err.items()}
        if verbose:
            print(f"Table vs CoolProp, {len(err['T [K]'])} random points, "
                  f"T {Tlo:g}-{Thi:g} °C, P {Plo / 1e5:g}-{Phi / 1e5:g} bar (max error): "
                  + ", ".join(f"{k} {v:.3g}" for k, v in out.items()))
        return out

    # ---- coarse copy for Excel (to look at; the model does not read it) ----
    def to_excel(self, path="sco2_table.xlsx", dT=1.0, dP_bar=1.0):
        import pandas as pd
        sT, sP = max(1, int(round(dT / self.dT))), max(1, int(round(dP_bar * 1e5 / self.dP)))
        jj, ii = np.arange(0, self.nP, sP), np.arange(0, self.nT, sT)
        J, I = np.meshgrid(jj, ii, indexing="ij")
        df = pd.DataFrame({"P [bar]": ((self.P0 + J * self.dP) / 1e5).ravel(),
                           "T [°C]": (self.T0 + I * self.dT).ravel(),
                           "h [J/kg]": self.h[J, I].ravel(),
                           "rho [kg/m3]": self.props[0][J, I].ravel(),
                           "cp [J/kg-K]": self.props[1][J, I].ravel(),
                           "mu [Pa-s]": self.props[2][J, I].ravel(),
                           "k [W/m-K]": self.props[3][J, I].ravel()})
        df.to_excel(path, index=False, sheet_name="sCO2 (CoolProp HEOS)")
        print(f"Saved: {os.path.abspath(path)}  ({len(df):,} rows)")
        return os.path.abspath(path)

    # ---- file ----
    def save(self, path):
        np.savez(path, grid=np.array([self.T0, self.dT, self.P0, self.dP]), h=self.h, props=self.props)

    @classmethod
    def load(cls, path):
        with np.load(path) as f:
            T0, dT, P0, dP = f["grid"]
            return cls(T0, dT, P0, dP, f["h"], *f["props"])


# =====================================================================
#  PART 3 - PUBLIC FUNCTION
# =====================================================================
def load_or_build_co2_table(path="sco2_table.npz", T_min=T_MIN_C, T_max=T_MAX_C, dT=DT_K,
                            P_min_bar=P_MIN_BAR, P_max_bar=P_MAX_BAR, dP_bar=DP_BAR,
                            workers=None, use=True, verbose=True):
    """Load the table from path. If the file is missing or has another grid, build it and save it.
    use=True: the model (properties.SCO2) reads from this table from now on."""
    want = np.array([T_min, dT, P_min_bar * 1e5, dP_bar * 1e5])
    tab = None
    if os.path.exists(path):
        t0 = time.perf_counter()
        tab = SCO2Table.load(path)
        same = (np.allclose([tab.T0, tab.dT, tab.P0, tab.dP], want, rtol=1e-9)
                and abs(tab.T1 - T_max) < tab.dT and abs(tab.P1 - P_max_bar * 1e5) < tab.dP)
        if same:
            if verbose:
                print(f"Loaded {tab} from {path} in {time.perf_counter() - t0:.1f} s")
        else:
            if verbose:
                print(f"{path} has another grid: building again")
            tab = None
    if tab is None:
        tab = build_co2_table(T_min, T_max, dT, P_min_bar, P_max_bar, dP_bar, workers, verbose)
        tab.save(path)
        if verbose:
            print(f"Saved: {os.path.abspath(path)} ({os.path.getsize(path) / 1e6:.0f} MB)")
    if use:
        import properties
        properties.use_co2_table(tab)
    return tab
