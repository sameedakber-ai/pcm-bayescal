"""Variance-based (Sobol) global sensitivity indices computed on an emulator."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from SALib.analyze import sobol as sobol_analyze
from SALib.sample import sobol as sobol_sample


def salib_problem(names: list[str], bounds: list[tuple[float, float]]) -> dict:
    return {"num_vars": len(names), "names": list(names), "bounds": [list(b) for b in bounds]}


def sobol_indices(
    f: Callable[[np.ndarray], np.ndarray],
    names: list[str],
    bounds: list[tuple[float, float]],
    n_base: int,
    seed: int,
    n_bootstrap: int,
) -> dict[str, dict[str, list[float]]]:
    """First-order (S1) and total (ST) Sobol indices of a scalar function.

    Uses Saltelli's sampling scheme with base size N = ``n_base``, i.e.
    N (d + 2) evaluations of ``f`` (no second-order indices). ``f`` maps an
    (m, d) array of parameters to (m,) outputs. Confidence half-widths are
    95% bootstrap intervals from SALib.
    """
    problem = salib_problem(names, bounds)
    X = sobol_sample.sample(problem, n_base, calc_second_order=False, seed=seed)
    Y = np.asarray(f(X), dtype=float)
    res = sobol_analyze.analyze(
        problem,
        Y,
        calc_second_order=False,
        num_resamples=n_bootstrap,
        seed=seed,
        print_to_console=False,
    )
    return {
        "S1": [float(v) for v in res["S1"]],
        "S1_conf": [float(v) for v in res["S1_conf"]],
        "ST": [float(v) for v in res["ST"]],
        "ST_conf": [float(v) for v in res["ST_conf"]],
        "n_evaluations": [len(X)],
    }
