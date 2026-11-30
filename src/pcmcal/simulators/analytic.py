"""Cheap analytic stand-in for the CFD model. FOR TESTS ONLY.

It produces smooth, monotone liquid-fraction curves and probe temperature
histories whose time scales depend on (log10Cu, dTm). It has no physical
content and is never used for reported results; the reporting code refuses
results whose backend is not OpenFOAM.
"""

from __future__ import annotations

import numpy as np

from pcmcal.cache import canonical_theta, hash_payload
from pcmcal.config import Config, to_dict
from pcmcal.postprocess import crossing_time, dense_times
from pcmcal.simulators.base import SimResult

# Shape constants of the stand-in (dimensionless; test fixture, not physics).
_TAU_FRACTION = 0.35
_CU_WEIGHT = 0.06
_DTM_WEIGHT = 0.18
_PROBE_DELAY = (0.6, 1.0, 1.6)
_PROBE_CU_WEIGHT = (0.10, -0.05, 0.02)
_SHAPE_EXPONENT = 2.0
_MUSHY_BUMP = 0.25


class AnalyticSimulator:
    """Closed-form test backend implementing the :class:`Simulator` protocol."""

    name = "analytic"

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg

    def cache_key(self, theta: np.ndarray | tuple[float, ...], mode: str) -> str:
        payload = {
            "backend": self.name,
            "mode": to_dict(self.cfg.mode(mode)),
            "theta": canonical_theta(theta),
            "n_dense": self.cfg.emulator.n_dense,
        }
        return hash_payload(payload)

    def run(self, theta: np.ndarray | tuple[float, ...], mode: str) -> SimResult:
        th = np.asarray(theta, dtype=float)
        p_cu, p_dt = self.cfg.parameters[0], self.cfg.parameters[1]
        x_cu = (th[0] - p_cu.low) / p_cu.width - 0.5
        x_dt = (th[1] - p_dt.low) / p_dt.width - 0.5
        m = self.cfg.mode(mode)
        t = dense_times(m.end_time, self.cfg.emulator.n_dense)
        tau = _TAU_FRACTION * m.end_time * (1 + _CU_WEIGHT * x_cu) * (1 + _DTM_WEIGHT * x_dt)
        progress = 1.0 - np.exp(-((t / tau) ** _SHAPE_EXPONENT))
        fl = progress if m.rising else 1.0 - progress
        T = np.empty((t.size, 3))
        for j, (delay, w) in enumerate(zip(_PROBE_DELAY, _PROBE_CU_WEIGHT, strict=True)):
            tau_j = tau * delay * (1 + w * x_cu)
            pj = 1.0 - np.exp(-((t / tau_j) ** _SHAPE_EXPONENT))
            bump = _MUSHY_BUMP * th[1] * np.sin(np.pi * pj)
            T[:, j] = (
                m.T_init_C
                + (m.T_wall_C - m.T_init_C) * pj
                - np.sign(m.T_wall_C - m.T_init_C) * bump
            )
        t90 = crossing_time(t, fl, m.threshold, m.rising)
        return SimResult(
            theta=tuple(float(v) for v in th),
            mode=mode,
            times=t,
            fl=fl,
            T_probes=T,
            t90=t90,
            wall_time=0.0,
            backend=self.name,
            key=self.cache_key(th, mode),
        )
