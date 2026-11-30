"""Gaussian-process emulators: PCA + independent GPs for time series, one GP for t90.

Shapes: X is (n, d) in physical parameter units; inputs are scaled to the unit
cube internally. A multi-output target Y is (n, p) with p = n_series * n_times,
stored series-major: [fl(t_1..t_K), P1(t_1..t_K), P2(...), P3(...)].
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import solve_triangular
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from pcmcal.config import EmulatorConfig
from pcmcal.design import scale_to_unit

SERIES = ("fl", "P1", "P2", "P3")
MATERN_NU = 2.5


def make_gp(n_dim: int, ecfg: EmulatorConfig, seed: int) -> GaussianProcessRegressor:
    """Matern-5/2 ARD kernel times a constant, plus a white-noise term."""
    kernel = ConstantKernel(1.0, tuple(ecfg.constant_bounds)) * Matern(
        length_scale=np.full(n_dim, 0.5),
        length_scale_bounds=tuple(ecfg.length_scale_bounds),
        nu=MATERN_NU,
    ) + WhiteKernel(1e-4, tuple(ecfg.noise_level_bounds))
    return GaussianProcessRegressor(
        kernel=kernel,
        normalize_y=False,
        n_restarts_optimizer=ecfg.n_restarts,
        random_state=seed,
    )


def gp_predict(gp: GaussianProcessRegressor, U: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Predictive mean (m,) and variance (m,) of a fitted GP at unit-cube inputs U (m, d).

    Same result as ``gp.predict(U, return_std=True)`` (the variance includes the
    fitted white-noise level), computed directly from the stored Cholesky factor
    because sklearn's input validation dominates the cost for small batches.
    The white-noise term contributes nothing to the cross-covariance.
    """
    k = gp.kernel_
    Ks = k.k1(U, gp.X_train_)
    mean = Ks @ gp.alpha_
    L_inv = getattr(gp, "_pcmcal_L_inv", None)
    if L_inv is None:
        L_inv = solve_triangular(gp.L_, np.eye(len(gp.L_)), lower=True, check_finite=False)
        gp._pcmcal_L_inv = L_inv
    V = L_inv @ Ks.T
    var = k.diag(U) - np.einsum("ij,ij->j", V, V)
    return mean, np.maximum(var, 0.0)


@dataclass
class ScalarEmulator:
    """GP for one scalar output (standardised internally)."""

    bounds: list[tuple[float, float]]
    ecfg: EmulatorConfig
    gp: GaussianProcessRegressor | None = None
    y_mean: float = 0.0
    y_std: float = 1.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> ScalarEmulator:
        """Fit on X (n, d) and y (n,); rows with non-finite y are dropped."""
        ok = np.isfinite(y)
        U = scale_to_unit(X[ok], self.bounds)
        self.y_mean = float(np.mean(y[ok]))
        self.y_std = float(np.std(y[ok])) or 1.0
        self.gp = make_gp(X.shape[1], self.ecfg, self.ecfg.seed)
        with warnings.catch_warnings():
            # Hyperparameters at a bound (for example a negligible nugget) are expected.
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.gp.fit(U, (y[ok] - self.y_mean) / self.y_std)
        return self

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Predictive mean (m,) and variance (m,) in output units."""
        assert self.gp is not None
        mu, var = gp_predict(self.gp, scale_to_unit(np.atleast_2d(X), self.bounds))
        return self.y_mean + self.y_std * mu, self.y_std**2 * var


@dataclass
class SeriesEmulator:
    """PCA-reduced multi-output GP emulator.

    Each output column (one signal at one time) is standardised by its own
    training mean and standard deviation, so every time point carries equal
    weight in the PCA. Columns that barely vary across the design (standard
    deviation below the ``degenerate_std`` floor of their signal kind) are
    divided by the floor instead, so that roundoff is not amplified.
    Components are kept until ``pca_variance`` of the standardised variance is
    explained. One GP is fitted per component score.
    The variance lost by truncation is added back per output as a constant
    (the mean squared training reconstruction residual).
    """

    bounds: list[tuple[float, float]]
    ecfg: EmulatorConfig
    n_series: int = len(SERIES)
    col_mean: np.ndarray = field(default_factory=lambda: np.zeros(0))
    col_scale: np.ndarray = field(default_factory=lambda: np.zeros(0))
    basis: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))  # (p, k)
    explained: np.ndarray = field(default_factory=lambda: np.zeros(0))
    trunc_var: np.ndarray = field(default_factory=lambda: np.zeros(0))  # (p,) standardised
    gps: list[GaussianProcessRegressor] = field(default_factory=list)

    def fit(self, X: np.ndarray, Y: np.ndarray) -> SeriesEmulator:
        _n, p = Y.shape
        k_t = p // self.n_series
        self.col_mean = Y.mean(axis=0)
        C = Y - self.col_mean
        floor = np.concatenate(
            [
                np.full(k_t, self.ecfg.degenerate_std["fl" if s == "fl" else "T"])
                for s in SERIES[: self.n_series]
            ]
        )
        self.col_scale = np.maximum(C.std(axis=0), floor)
        scale = self.col_scale
        Z = C / scale
        _, svals, vt = np.linalg.svd(Z, full_matrices=False)
        var = svals**2
        frac = np.cumsum(var) / var.sum()
        k = int(np.searchsorted(frac, self.ecfg.pca_variance) + 1)
        k = min(k, len(svals))
        self.basis = vt[:k].T
        self.explained = var[:k] / var.sum()
        scores = Z @ self.basis
        resid = Z - scores @ self.basis.T
        self.trunc_var = np.mean(resid**2, axis=0)
        U = scale_to_unit(X, self.bounds)
        self.gps = []
        for j in range(k):
            gp = make_gp(X.shape[1], self.ecfg, self.ecfg.seed + j)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                gp.fit(U, scores[:, j])
            self.gps.append(gp)
        return self

    @property
    def n_components(self) -> int:
        return self.basis.shape[1]

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Predictive mean (m, p) and marginal variance (m, p) in output units."""
        U = scale_to_unit(np.atleast_2d(X), self.bounds)
        mus, vs = [], []
        for gp in self.gps:
            mu, var = gp_predict(gp, U)
            mus.append(mu)
            vs.append(var)
        M = np.column_stack(mus)  # (m, k)
        V = np.column_stack(vs)  # (m, k)
        mean = self.col_mean + (M @ self.basis.T) * self.col_scale
        var = (V @ (self.basis.T**2) + self.trunc_var) * self.col_scale**2
        return mean, var


@dataclass
class Emulator:
    """Series emulator plus a t90 emulator for one mode, with the time grid."""

    mode: str
    times: np.ndarray  # (K,) sample times, s
    series: SeriesEmulator
    t90: ScalarEmulator
    n_train: int
    fit_seconds: float

    def predict_series(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.series.predict(X)

    def predict_t90(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.t90.predict(X)

    def split(self, Y: np.ndarray) -> dict[str, np.ndarray]:
        """Split an (m, p) series-major array into {name: (m, K)}."""
        K = len(self.times)
        return {name: Y[:, i * K : (i + 1) * K] for i, name in enumerate(SERIES)}


def fit_emulator(
    mode: str,
    times: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    t90: np.ndarray,
    bounds: list[tuple[float, float]],
    ecfg: EmulatorConfig,
) -> Emulator:
    """Fit the series and t90 emulators on X (n, d), Y (n, p) and t90 (n,)."""
    t0 = time.perf_counter()
    se = SeriesEmulator(bounds=bounds, ecfg=ecfg).fit(X, Y)
    te = ScalarEmulator(bounds=bounds, ecfg=ecfg).fit(X, t90)
    return Emulator(
        mode=mode,
        times=times,
        series=se,
        t90=te,
        n_train=len(X),
        fit_seconds=time.perf_counter() - t0,
    )


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of determination 1 - SS_res / SS_tot (NaN if SS_tot = 0)."""
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def nrmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """RMSE divided by the range of y_true."""
    rng = float(np.max(y_true) - np.min(y_true))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    return rmse / rng if rng > 0 else float("nan")


def series_scores(
    y_true: np.ndarray, y_pred: np.ndarray, degenerate_std: float
) -> dict[str, float | int]:
    """Holdout scores of one series, y arrays (m points, K times).

    r2_time_avg: mean over times of the across-point R^2, skipping times where
    the CFD values vary by less than ``degenerate_std`` (R^2 is undefined there).
    r2_pooled: R^2 over all (point, time) pairs. nrmse: RMSE / range over all pairs.
    """
    r2s = []
    for k in range(y_true.shape[1]):
        if np.std(y_true[:, k]) < degenerate_std:
            continue
        r2s.append(r2_score(y_true[:, k], y_pred[:, k]))
    return {
        "r2_time_avg": float(np.mean(r2s)) if r2s else float("nan"),
        "r2_min_time": float(np.min(r2s)) if r2s else float("nan"),
        "n_times_scored": len(r2s),
        "r2_pooled": r2_score(y_true.ravel(), y_pred.ravel()),
        "nrmse": nrmse(y_true.ravel(), y_pred.ravel()),
        "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
    }
