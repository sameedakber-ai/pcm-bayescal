"""Space-filling designs over the parameter box."""

from __future__ import annotations

import warnings

import numpy as np
from scipy.stats import qmc

from pcmcal.config import Config


def scale_to_box(u: np.ndarray, bounds: list[tuple[float, float]]) -> np.ndarray:
    """Map points from the unit cube to the parameter box.

    Args:
        u: (n, d) points in [0, 1]^d.
        bounds: d pairs (low, high).

    Returns:
        (n, d) points in physical parameter units.
    """
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    return lo + np.asarray(u) * (hi - lo)


def scale_to_unit(theta: np.ndarray, bounds: list[tuple[float, float]]) -> np.ndarray:
    """Inverse of :func:`scale_to_box`: (n, d) parameters -> (n, d) unit-cube points."""
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    return (np.asarray(theta) - lo) / (hi - lo)


def sobol_design(
    n: int, bounds: list[tuple[float, float]], seed: int, scramble: bool
) -> np.ndarray:
    """Scrambled Sobol design of ``n`` points over ``bounds``; returns (n, d)."""
    sampler = qmc.Sobol(d=len(bounds), scramble=scramble, seed=seed)
    with warnings.catch_warnings():
        # n need not be a power of 2 (the 10-point holdout); balance is not required there.
        warnings.simplefilter("ignore", UserWarning)
        u = sampler.random(n)
    return scale_to_box(u, bounds)


def training_design(cfg: Config) -> np.ndarray:
    """The (n_train, d) Sobol training design."""
    d = cfg.design
    return sobol_design(d.n_train, cfg.bounds, d.seed_train, d.scramble)


def holdout_design(cfg: Config) -> np.ndarray:
    """The (n_holdout, d) holdout design, drawn from a Sobol sequence with a separate seed."""
    d = cfg.design
    return sobol_design(d.n_holdout, cfg.bounds, d.seed_holdout, d.scramble)


def candidate_points(cfg: Config, n: int, seed: int) -> np.ndarray:
    """(n, d) candidate points for adaptive refinement (uniform random over the box)."""
    rng = np.random.default_rng(seed)
    return scale_to_box(rng.random((n, len(cfg.bounds))), cfg.bounds)
