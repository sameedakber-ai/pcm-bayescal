"""Bayesian calibration on an emulator: likelihood, emcee sampling, grid posterior.

The data vector y (p,) holds the observed signals on the sample-time grid in
series-major order (fl, P1, P2, P3). The likelihood is Gaussian and
independent across entries, with variance sigma_obs^2 + emulator variance:

    log L(theta) = -1/2 sum_j [ (y_j - mu_j(theta))^2 / s_j^2 + log(2 pi s_j^2) ],
    s_j^2 = sigma_j^2 + v_j(theta).

The prior is uniform on the parameter box.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import arviz as az
import emcee
import numpy as np

from pcmcal.config import CalibrationConfig
from pcmcal.design import scale_to_box
from pcmcal.emulator import SERIES, Emulator


def noise_sigma(cal: CalibrationConfig, n_times: int) -> np.ndarray:
    """(p,) observation standard deviations: sigma_fl for fl, sigma_T for the probes."""
    return np.concatenate(
        [np.full(n_times, cal.sigma_fl if s == "fl" else cal.sigma_T) for s in SERIES]
    )


def synthetic_observations(clean: np.ndarray, sigma: np.ndarray, seed: int) -> np.ndarray:
    """Add independent Gaussian noise N(0, sigma^2) to a (p,) clean signal vector."""
    rng = np.random.default_rng(seed)
    return clean + rng.normal(0.0, sigma)


def in_box(theta: np.ndarray, bounds: list[tuple[float, float]]) -> np.ndarray:
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    return np.all((theta >= lo) & (theta <= hi), axis=-1)


def log_likelihood(
    emu: Emulator, theta: np.ndarray, y: np.ndarray, sigma: np.ndarray
) -> np.ndarray:
    """(m,) Gaussian log-likelihood for (m, d) parameter vectors."""
    mu, var = emu.predict_series(np.atleast_2d(theta))
    s2 = sigma**2 + var
    return -0.5 * np.sum((y - mu) ** 2 / s2 + np.log(2.0 * math.pi * s2), axis=1)


def make_log_posterior(
    emu: Emulator, y: np.ndarray, sigma: np.ndarray, bounds: list[tuple[float, float]]
) -> Callable[[np.ndarray], np.ndarray]:
    """Vectorised log posterior (uniform prior, unnormalised) for emcee."""
    log_prior = -float(np.sum(np.log([b[1] - b[0] for b in bounds])))

    def logp(theta: np.ndarray) -> np.ndarray:
        theta = np.atleast_2d(theta)
        out = np.full(len(theta), -np.inf)
        ok = in_box(theta, bounds)
        if ok.any():
            out[ok] = log_likelihood(emu, theta[ok], y, sigma) + log_prior
        return out

    return logp


@dataclass
class MCMCResult:
    """Posterior samples and convergence diagnostics.

    samples: (n_kept * n_walkers, d) flattened post-burn-in samples.
    chain: (n_walkers, n_kept, d) post-burn-in chain (walkers as chains).
    tau: (d,) integrated autocorrelation time in steps (whole chain).
    """

    samples: np.ndarray
    chain: np.ndarray
    tau: np.ndarray
    n_steps: int
    burn: int
    acceptance: float
    ess_bulk: np.ndarray
    rhat: np.ndarray
    converged: bool


def run_mcmc(
    logp: Callable[[np.ndarray], np.ndarray],
    bounds: list[tuple[float, float]],
    n_walkers: int,
    seed: int,
    chunk: int,
    max_steps: int,
    tau_factor: float,
) -> MCMCResult:
    """Affine-invariant ensemble sampling (emcee) until n_steps >= tau_factor * max(tau).

    Walkers start uniformly over the prior box (overdispersed). After each
    ``chunk`` steps the autocorrelation time is estimated on the full chain;
    sampling stops when the chain is long enough or ``max_steps`` is reached.
    The first ceil(5 * max(tau)) steps are discarded as burn-in.
    """
    rng = np.random.default_rng(seed)
    d = len(bounds)
    p0 = scale_to_box(rng.random((n_walkers, d)), bounds)
    sampler = emcee.EnsembleSampler(n_walkers, d, logp, vectorize=True)
    sampler.random_state = np.random.RandomState(int(rng.integers(2**31 - 1))).get_state()
    state = p0
    n = 0
    tau = np.full(d, np.inf)
    converged = False
    while n < max_steps:
        state = sampler.run_mcmc(state, chunk, progress=False)
        n += chunk
        tau = sampler.get_autocorr_time(tol=0)
        if np.all(np.isfinite(tau)) and n >= tau_factor * np.max(tau):
            converged = True
            break
    burn = math.ceil(5 * np.max(tau)) if np.all(np.isfinite(tau)) else n // 2
    chain = sampler.get_chain(discard=burn)  # (steps, walkers, d)
    chain_w = np.transpose(chain, (1, 0, 2))
    idata = az.from_dict(posterior={f"x{i}": chain_w[:, :, i] for i in range(d)})
    ess = az.ess(idata, method="bulk")
    rhat = az.rhat(idata)
    return MCMCResult(
        samples=chain.reshape(-1, d),
        chain=chain_w,
        tau=np.asarray(tau),
        n_steps=n,
        burn=burn,
        acceptance=float(np.mean(sampler.acceptance_fraction)),
        ess_bulk=np.array([float(ess[f"x{i}"]) for i in range(d)]),
        rhat=np.array([float(rhat[f"x{i}"]) for i in range(d)]),
        converged=converged,
    )


@dataclass
class GridPosterior:
    """Posterior on a regular grid of cell centres over a 2D box.

    axes: two (n,) arrays of grid coordinates; density: (n, n) normalised so that
    sum(density) * dx * dy = 1, indexed [i (param 0), j (param 1)].
    """

    axes: tuple[np.ndarray, np.ndarray]
    density: np.ndarray
    log_post: np.ndarray

    def marginal(self, k: int) -> np.ndarray:
        dx = [a[1] - a[0] for a in self.axes]
        return self.density.sum(axis=1 - k) * dx[1 - k]


def grid_posterior(
    logp: Callable[[np.ndarray], np.ndarray],
    bounds: list[tuple[float, float]],
    n: int,
    batch: int = 4000,
) -> GridPosterior:
    """Brute-force posterior on an n x n grid of cell centres (2 parameters only)."""
    if len(bounds) != 2:
        raise ValueError("grid posterior is implemented for 2 parameters")
    axes = tuple(lo + (np.arange(n) + 0.5) * (hi - lo) / n for lo, hi in bounds)
    A, B = np.meshgrid(axes[0], axes[1], indexing="ij")
    pts = np.column_stack([A.ravel(), B.ravel()])
    lp = np.concatenate([logp(pts[i : i + batch]) for i in range(0, len(pts), batch)])
    lp = lp.reshape(n, n)
    w = np.exp(lp - lp.max())
    dx = (bounds[0][1] - bounds[0][0]) / n
    dy = (bounds[1][1] - bounds[1][0]) / n
    dens = w / (w.sum() * dx * dy)
    return GridPosterior(axes=(axes[0], axes[1]), density=dens, log_post=lp)


def grid_marginal_summary(gp: GridPosterior, k: int, mass: float) -> tuple[float, float, float]:
    """(mean, lower, upper) of the k-th marginal; equal-tailed interval of ``mass``.

    The marginal density is treated as piecewise constant on grid cells, so the
    CDF is piecewise linear between cell edges.
    """
    x = gp.axes[k]
    h = x[1] - x[0]
    pdf = gp.marginal(k)
    prob = pdf * h
    prob = prob / prob.sum()
    mean = float(np.sum(x * prob))
    edges = np.concatenate([[x[0] - h / 2], x + h / 2])
    cdf = np.concatenate([[0.0], np.cumsum(prob)])
    a = (1 - mass) / 2
    lo = float(np.interp(a, cdf, edges))
    hi = float(np.interp(1 - a, cdf, edges))
    return mean, lo, hi


def sample_summary(samples: np.ndarray, mass: float) -> list[tuple[float, float, float]]:
    """Per-parameter (mean, lower, upper) with an equal-tailed interval of ``mass``."""
    a = 100 * (1 - mass) / 2
    return [
        (float(np.mean(s)), float(np.percentile(s, a)), float(np.percentile(s, 100 - a)))
        for s in samples.T
    ]


def hpd_level(density: np.ndarray, mass: float) -> float:
    """Density threshold whose superlevel set holds ``mass`` of a gridded density."""
    d = np.sort(density.ravel())[::-1]
    c = np.cumsum(d) / d.sum()
    return float(d[np.searchsorted(c, mass)])


def inside_hpd(gp: GridPosterior, theta: np.ndarray, mass: float) -> bool:
    """Whether ``theta`` lies in the ``mass`` highest-posterior-density region of the grid."""
    i = int(np.argmin(np.abs(gp.axes[0] - theta[0])))
    j = int(np.argmin(np.abs(gp.axes[1] - theta[1])))
    return bool(gp.density[i, j] >= hpd_level(gp.density, mass))


def predictive_draws(
    emu: Emulator, samples: np.ndarray, n: int, seed: int, sigma: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Posterior predictive draws of the observed signals.

    Picks ``n`` posterior samples, evaluates the emulator, and adds emulator and
    observation noise. Returns (latent mean draws (n, p), noisy draws (n, p)).
    """
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(samples), size=n, replace=len(samples) < n)
    mu, var = emu.predict_series(samples[idx])
    noisy = mu + rng.normal(size=mu.shape) * np.sqrt(var + sigma**2)
    return mu, noisy


def band_coverage(y: np.ndarray, draws: np.ndarray, mass: float) -> float:
    """Fraction of observations y (p,) inside the central ``mass`` band of draws (n, p)."""
    a = 100 * (1 - mass) / 2
    lo = np.percentile(draws, a, axis=0)
    hi = np.percentile(draws, 100 - a, axis=0)
    return float(np.mean((y >= lo) & (y <= hi)))


@dataclass
class CalibrationOutcome:
    """MCMC and grid posteriors for one data set, with their comparison."""

    mcmc: MCMCResult
    grid: GridPosterior | None
    mcmc_summary: list[tuple[float, float, float]]
    grid_summary: list[tuple[float, float, float]] | None
    agreement: list[dict[str, float]] | None
    agreement_pass: bool | None


def calibrate(
    emu: Emulator,
    y: np.ndarray,
    sigma: np.ndarray,
    bounds: list[tuple[float, float]],
    cal: CalibrationConfig,
) -> CalibrationOutcome:
    """Sample the posterior with emcee and, for 2 parameters, cross-check on a grid.

    Agreement: for each parameter the differences between the MCMC and grid
    marginal means and 90% interval end points, divided by the prior width,
    must not exceed ``cal.agreement_tolerance``.
    """
    logp = make_log_posterior(emu, y, sigma, bounds)
    m = cal.mcmc
    res = run_mcmc(logp, bounds, m.n_walkers, m.seed, m.chunk, m.max_steps, m.tau_factor)
    ms = sample_summary(res.samples, cal.credible_mass)
    if len(bounds) != 2:
        return CalibrationOutcome(res, None, ms, None, None, None)
    gp = grid_posterior(logp, bounds, cal.grid.n)
    gs = [grid_marginal_summary(gp, k, cal.credible_mass) for k in range(2)]
    agreement = []
    for k, (lo, hi) in enumerate(bounds):
        w = hi - lo
        agreement.append(
            {
                "mean": abs(ms[k][0] - gs[k][0]) / w,
                "lower": abs(ms[k][1] - gs[k][1]) / w,
                "upper": abs(ms[k][2] - gs[k][2]) / w,
            }
        )
    ok = all(max(a.values()) <= cal.agreement_tolerance for a in agreement)
    return CalibrationOutcome(res, gp, ms, gs, agreement, ok)


def contains(summary: list[tuple[float, float, float]], theta: np.ndarray) -> list[bool]:
    """Per parameter, whether theta lies in the (lower, upper) interval of a summary."""
    return [bool(lo <= t <= hi) for (_, lo, hi), t in zip(summary, theta, strict=False)]


def signal_rmse(y: np.ndarray, pred: np.ndarray, n_times: int) -> dict[str, float]:
    """RMSE per signal between two (p,) series-major vectors."""
    return {
        s: float(
            np.sqrt(
                np.mean(
                    (y[i * n_times : (i + 1) * n_times] - pred[i * n_times : (i + 1) * n_times])
                    ** 2
                )
            )
        )
        for i, s in enumerate(SERIES)
    }
