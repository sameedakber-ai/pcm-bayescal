"""Parsing of OpenFOAM function-object output, time-grid resampling and t90 extraction.

All functions here are pure: they take text or arrays and return arrays.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np


def _numeric_rows(text: str) -> list[list[str]]:
    rows = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        rows.append(s.split())
    return rows


def parse_vol_field_value(text: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Parse a ``volFieldValue.dat`` file.

    Returns:
        times: (n,) s.
        columns: mapping from column header (e.g. ``volAverage(T)``) to (n,) values.
    """
    header: list[str] | None = None
    for line in text.splitlines():
        if line.startswith("# Time"):
            header = line.lstrip("#").split()
    if header is None:
        raise ValueError("volFieldValue file has no '# Time' header")
    rows = _numeric_rows(text)
    data = np.array([[float(v) for v in r] for r in rows], dtype=float).reshape(-1, len(header))
    times = data[:, 0]
    cols = {name: data[:, i] for i, name in enumerate(header) if i > 0}
    return _dedupe_restarts(times, cols)


_PROBE_RE = re.compile(r"#\s*Probe\s+(\d+)\s+\(([^)]*)\)")


def parse_probes(text: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse a scalar ``probes`` output file.

    Returns:
        times: (n,) s.
        values: (n, n_probes) field values.
        locations: (n_probes, 3) probe coordinates in m.
    """
    locs = []
    for m in _PROBE_RE.finditer(text):
        locs.append([float(v) for v in m.group(2).split()])
    if not locs:
        raise ValueError("probes file has no probe location header")
    rows = _numeric_rows(text)
    data = np.array([[float(v) for v in r] for r in rows], dtype=float)
    if data.ndim != 2 or data.shape[1] != len(locs) + 1:
        raise ValueError(f"expected {len(locs) + 1} columns in probes file, got {data.shape}")
    times, cols = _dedupe_restarts(data[:, 0], {"v": data[:, 1:]})
    return times, cols["v"], np.array(locs)


def parse_wall_heat_flux(text: str, patch: str) -> tuple[np.ndarray, np.ndarray]:
    """Parse ``wallHeatFlux.dat`` for one patch.

    Returns:
        times: (n,) s.
        Q: (n,) integrated heat flow into the domain through ``patch`` in W
           (for the mesh depth used by the case).
    """
    header: list[str] | None = None
    for line in text.splitlines():
        if line.startswith("# Time"):
            header = re.split(r"\t+|\s{2,}", line.lstrip("#").strip())
    if header is None:
        raise ValueError("wallHeatFlux file has no '# Time' header")
    q_col = next(i for i, h in enumerate(header) if h.startswith("Q"))
    times, qs = [], []
    for r in _numeric_rows(text):
        if r[1] != patch:
            continue
        times.append(float(r[0]))
        qs.append(float(r[q_col]))
    if not times:
        raise ValueError(f"no rows for patch {patch!r} in wallHeatFlux file")
    t, cols = _dedupe_restarts(np.array(times), {"Q": np.array(qs)})
    return t, cols["Q"]


def _dedupe_restarts(
    times: np.ndarray, cols: dict[str, np.ndarray]
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Keep the last occurrence of any repeated time and sort by time."""
    order = np.argsort(times, kind="stable")
    t_sorted = times[order]
    keep = np.ones(len(t_sorted), dtype=bool)
    keep[:-1] = t_sorted[1:] != t_sorted[:-1]
    idx = order[keep]
    return times[idx], {k: v[idx] for k, v in cols.items()}


def sample_times(end_time: float, n: int) -> np.ndarray:
    """The fixed observation grid t_k = end_time * k / n, k = 1..n (s); shape (n,)."""
    return end_time * np.arange(1, n + 1) / n


def dense_times(end_time: float, n: int) -> np.ndarray:
    """A uniform grid of ``n`` times from 0 to end_time inclusive (s); shape (n,)."""
    return np.linspace(0.0, end_time, n)


def resample(times: np.ndarray, values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Linear interpolation of ``values`` (n,) or (n, m) from ``times`` onto ``grid``.

    Raises ValueError if the grid extends beyond the simulated time range by more
    than a relative tolerance of 1e-9 (that would be extrapolation).
    """
    span = times[-1] - times[0]
    tol = 1e-9 * max(span, 1.0)
    if grid[0] < times[0] - tol or grid[-1] > times[-1] + tol:
        raise ValueError(
            f"grid [{grid[0]}, {grid[-1]}] exceeds simulated range [{times[0]}, {times[-1]}]"
        )
    g = np.clip(grid, times[0], times[-1])
    values = np.asarray(values)
    if values.ndim == 1:
        return np.interp(g, times, values)
    return np.column_stack([np.interp(g, times, values[:, j]) for j in range(values.shape[1])])


def crossing_time(times: np.ndarray, series: np.ndarray, threshold: float, rising: bool) -> float:
    """First time the series reaches ``threshold``, by linear interpolation.

    For ``rising=True`` this is the first t with series(t) >= threshold; for
    ``rising=False`` the first t with series(t) <= threshold. Returns NaN if the
    threshold is never reached within the series.
    """
    s = np.asarray(series, dtype=float)
    hit = s >= threshold if rising else s <= threshold
    if not hit.any():
        return math.nan
    i = int(np.argmax(hit))
    if i == 0:
        return float(times[0])
    t0, t1 = times[i - 1], times[i]
    s0, s1 = s[i - 1], s[i]
    if s1 == s0:
        return float(t1)
    return float(t0 + (threshold - s0) * (t1 - t0) / (s1 - s0))


@dataclass(frozen=True)
class EnergyBalance:
    """Energy balance of a closed cavity heated or cooled through one wall.

    Attributes:
        q_in: heat that entered through the wall, J (per case depth).
        de_sensible: change in sensible energy, J.
        de_latent: change in latent energy, J.
        rel_error: (q_in - (de_sensible + de_latent)) / |q_in|.
    """

    q_in: float
    de_sensible: float
    de_latent: float
    rel_error: float


def energy_balance(
    t_wall: np.ndarray,
    q_wall: np.ndarray,
    t_vol: np.ndarray,
    T_avg: np.ndarray,
    fl_avg: np.ndarray,
    volume: float,
    density: float,
    cp: float,
    latent_heat: float,
) -> EnergyBalance:
    """Compare wall heat input with the change in stored energy.

    The wall heat flow Q (W) reported at the end of each implicit Euler step is
    the flux the step used, so the heat input is sum_n Q_n (t_n - t_{n-1})
    over n >= 1. Stored energy is rho V (cp (T_avg - T_avg(0)) + L (f_l - f_l(0))).

    Args:
        t_wall, q_wall: (n,) wall heat-flow series, s and W.
        t_vol, T_avg, fl_avg: (m,) volume-averaged temperature (K) and liquid fraction.
        volume: case volume, m^3.
        density, cp, latent_heat: SI property values.
    """
    dt = np.diff(t_wall)
    q_in = float(np.sum(q_wall[1:] * dt))
    de_s = float(density * volume * cp * (T_avg[-1] - T_avg[0]))
    de_l = float(density * volume * latent_heat * (fl_avg[-1] - fl_avg[0]))
    if not np.isclose(t_wall[-1], t_vol[-1], rtol=1e-6, atol=0.0):
        raise ValueError("wall heat flux and volume averages end at different times")
    rel = (q_in - (de_s + de_l)) / abs(q_in)
    return EnergyBalance(q_in=q_in, de_sensible=de_s, de_latent=de_l, rel_error=float(rel))


def parse_scalar_field(text: str) -> np.ndarray:
    """Parse the internalField of an ASCII OpenFOAM volScalarField file; returns (n_cells,).

    Handles both ``uniform`` and ``nonuniform List<scalar>`` forms (the uniform
    form returns a length-1 array).
    """
    m = re.search(r"internalField\s+uniform\s+([^;]+);", text)
    if m:
        return np.array([float(m.group(1))])
    m = re.search(r"internalField\s+nonuniform\s+List<scalar>\s*(\d+)\s*\(", text)
    if not m:
        raise ValueError("could not find internalField")
    n = int(m.group(1))
    body = text[m.end() :]
    end = body.index(")")
    vals = np.array(body[:end].split(), dtype=float)
    if len(vals) != n:
        raise ValueError(f"expected {n} values, found {len(vals)}")
    return vals
