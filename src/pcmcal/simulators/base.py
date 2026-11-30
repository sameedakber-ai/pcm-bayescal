"""Simulator protocol and the result record shared by all backends."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

PROBE_NAMES = ("P1", "P2", "P3")


@dataclass
class SimResult:
    """Parsed outputs of one simulation.

    Attributes:
        theta: parameter vector (log10Cu, dTm[, ...]).
        mode: "melting" or "solidification".
        times: (n,) dense output times in s, from 0 to the end time.
        fl: (n,) volume-averaged liquid fraction.
        T_probes: (n, 3) probe temperatures in degC (P1, P2, P3).
        t90: time in s at which f_l first crosses the mode threshold; NaN if never.
        wall_time: simulator wall-clock time in s (0 for cached analytic runs).
        backend: name of the backend that produced the result.
        key: cache key (empty if uncached).
        extra: backend-specific scalars (energy balance, cell counts, ...).
    """

    theta: tuple[float, ...]
    mode: str
    times: np.ndarray
    fl: np.ndarray
    T_probes: np.ndarray
    t90: float
    wall_time: float
    backend: str
    key: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def reached(self) -> bool:
        return not math.isnan(self.t90)

    def to_json(self) -> dict[str, Any]:
        return {
            "theta": list(self.theta),
            "mode": self.mode,
            "times": self.times.tolist(),
            "fl": self.fl.tolist(),
            "T_probes": self.T_probes.tolist(),
            "t90": None if math.isnan(self.t90) else self.t90,
            "wall_time": self.wall_time,
            "backend": self.backend,
            "key": self.key,
            "extra": self.extra,
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> SimResult:
        return cls(
            theta=tuple(float(v) for v in d["theta"]),
            mode=d["mode"],
            times=np.asarray(d["times"], dtype=float),
            fl=np.asarray(d["fl"], dtype=float),
            T_probes=np.asarray(d["T_probes"], dtype=float).reshape(-1, len(PROBE_NAMES)),
            t90=math.nan if d["t90"] is None else float(d["t90"]),
            wall_time=float(d["wall_time"]),
            backend=d["backend"],
            key=d.get("key", ""),
            extra=dict(d.get("extra", {})),
        )

    def signals(self, grid: np.ndarray) -> dict[str, np.ndarray]:
        """Interpolate the four observed signals onto ``grid`` (s).

        Returns a mapping with keys "fl", "P1", "P2", "P3", each of shape (len(grid),).
        """
        out = {"fl": np.interp(grid, self.times, self.fl)}
        for j, name in enumerate(PROBE_NAMES):
            out[name] = np.interp(grid, self.times, self.T_probes[:, j])
        return out


class Simulator(Protocol):
    """A backend that maps (theta, mode) to a :class:`SimResult`."""

    name: str

    def run(self, theta: np.ndarray | tuple[float, ...], mode: str) -> SimResult: ...

    def cache_key(self, theta: np.ndarray | tuple[float, ...], mode: str) -> str: ...
