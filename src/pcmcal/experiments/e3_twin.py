"""E3: twin experiment. Can calibration on the melting emulator recover known parameters?

Synthetic observations come from an actual CFD run at theta* (not from the
emulator), sampled on the 25-time grid, with seeded Gaussian noise.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from pcmcal.calibration import (
    CalibrationOutcome,
    band_coverage,
    calibrate,
    contains,
    inside_hpd,
    noise_sigma,
    predictive_draws,
    signal_rmse,
    synthetic_observations,
)
from pcmcal.config import Config
from pcmcal.emulator import SERIES, Emulator
from pcmcal.experiments.campaign import truth_theta
from pcmcal.experiments.common import Paths, batch, make_simulator, write_json
from pcmcal.experiments.e1_emulator import load_emulator
from pcmcal.postprocess import sample_times
from pcmcal.simulators.base import SimResult

log = logging.getLogger(__name__)

QUANTILES = (5.0, 50.0, 95.0)


def series_vector(r: SimResult, grid: np.ndarray) -> np.ndarray:
    """(4K,) series-major signal vector of a result on ``grid``."""
    sig = r.signals(grid)
    return np.concatenate([sig[s] for s in SERIES])


def observations(
    cfg: Config, paths: Paths, backend: str, mode: str
) -> tuple[np.ndarray, SimResult, np.ndarray, np.ndarray]:
    """(grid, truth run, noisy observations y, sigma) for a mode's synthetic truth."""
    sim = make_simulator(cfg, paths, backend)
    grid = sample_times(cfg.mode(mode).end_time, cfg.emulator.n_times)
    out = batch(cfg, paths, sim, np.array([truth_theta(cfg, mode)]), mode)
    truth = out.results[0]
    if truth is None:
        raise RuntimeError(f"synthetic-truth run failed for {mode}")
    sigma = noise_sigma(cfg.calibration, cfg.emulator.n_times)
    y = synthetic_observations(series_vector(truth, grid), sigma, cfg.calibration.noise_seed[mode])
    return grid, truth, y, sigma


def run_cfd(cfg: Config, paths: Paths, backend: str, theta: np.ndarray, mode: str) -> SimResult:
    sim = make_simulator(cfg, paths, backend)
    r = batch(cfg, paths, sim, np.atleast_2d(theta), mode).results[0]
    if r is None:
        raise RuntimeError(f"CFD run at {theta} ({mode}) failed")
    return r


def outcome_dict(cfg: Config, oc: CalibrationOutcome, theta_true: np.ndarray) -> dict[str, Any]:
    """JSON-ready summary of a calibration, including recovery of ``theta_true``."""
    mass = cfg.calibration.credible_mass
    names = cfg.param_names
    mres = oc.mcmc
    d: dict[str, Any] = {
        "theta_true": theta_true,
        "mcmc": {
            "n_walkers": cfg.calibration.mcmc.n_walkers,
            "n_steps": mres.n_steps,
            "burn": mres.burn,
            "tau": mres.tau,
            "n_steps_over_tau": mres.n_steps / float(np.max(mres.tau)),
            "converged": mres.converged,
            "acceptance": mres.acceptance,
            "ess_bulk": mres.ess_bulk,
            "rhat": mres.rhat,
            "summary": {
                n: {"mean": s[0], "lower": s[1], "upper": s[2]}
                for n, s in zip(names, oc.mcmc_summary, strict=False)
            },
        },
        "credible_mass": mass,
        "contains_truth": dict(zip(names, contains(oc.mcmc_summary, theta_true), strict=False)),
        "abs_error_of_mean": {
            n: abs(s[0] - t) for n, s, t in zip(names, oc.mcmc_summary, theta_true, strict=False)
        },
        "interval_width": {n: s[2] - s[1] for n, s in zip(names, oc.mcmc_summary, strict=False)},
        "interval_width_fraction_of_prior": {
            p.name: (s[2] - s[1]) / p.width
            for p, s in zip(cfg.parameters, oc.mcmc_summary, strict=False)
        },
    }
    if oc.grid is not None:
        d["grid"] = {
            "n": cfg.calibration.grid.n,
            "summary": {
                n: {"mean": s[0], "lower": s[1], "upper": s[2]}
                for n, s in zip(names, oc.grid_summary, strict=False)
            },
            "agreement_fraction_of_prior": dict(zip(names, oc.agreement, strict=False)),
            "agreement_pass": oc.agreement_pass,
            "truth_in_hpd": inside_hpd(oc.grid, theta_true, mass),
        }
    return d


def predictive_summary(
    cfg: Config, emu: Emulator, samples: np.ndarray, y: np.ndarray, sigma: np.ndarray, seed: int
) -> dict[str, Any]:
    """Posterior predictive quantiles of the signals and of t90, and band coverage of y."""
    latent, noisy = predictive_draws(emu, samples, cfg.calibration.n_predictive, seed, sigma)
    mass = cfg.calibration.credible_mass
    idx = np.random.default_rng(seed).choice(
        len(samples), size=cfg.calibration.n_predictive, replace=False
    )
    t_mu, t_var = emu.predict_t90(samples[idx])
    t_draw = t_mu + np.sqrt(t_var) * np.random.default_rng(seed + 1).normal(size=t_mu.shape)
    K = cfg.emulator.n_times
    cov_by_signal = {
        s: band_coverage(y[i * K : (i + 1) * K], noisy[:, i * K : (i + 1) * K], mass)
        for i, s in enumerate(SERIES)
    }
    return {
        "latent_quantiles": np.percentile(latent, QUANTILES, axis=0),
        "noisy_quantiles": np.percentile(noisy, QUANTILES, axis=0),
        "quantile_levels": QUANTILES,
        "band_coverage": band_coverage(y, noisy, mass),
        "band_coverage_by_signal": cov_by_signal,
        "t90_mean_s": float(np.mean(t_draw)),
        "t90_quantiles_s": np.percentile(t_draw, QUANTILES),
    }


def run(cfg: Config, paths: Paths, backend: str) -> dict[str, Any]:
    mode = "melting"
    cal = cfg.calibration
    grid, truth, y, sigma = observations(cfg, paths, backend, mode)
    emu = load_emulator(cfg, paths, backend, mode)
    theta_true = np.array(truth_theta(cfg, mode))
    oc = calibrate(emu, y, sigma, cfg.bounds, cal)
    summary = outcome_dict(cfg, oc, theta_true)
    post_mean = np.array([s[0] for s in oc.mcmc_summary])
    closing = run_cfd(cfg, paths, backend, post_mean, mode)
    K = cfg.emulator.n_times
    rmse_post = signal_rmse(y, series_vector(closing, grid), K)
    rmse_truth = signal_rmse(y, series_vector(truth, grid), K)
    sig = {s: (cal.sigma_fl if s == "fl" else cal.sigma_T) for s in SERIES}
    ratio = {s: rmse_post[s] / sig[s] for s in SERIES}
    summary.update(
        {
            "mode": mode,
            "sample_times_s": grid,
            "observations": y,
            "sigma": sigma,
            "truth_t90_s": truth.t90,
            "closing_loop": {
                "theta": post_mean,
                "t90_s": closing.t90,
                "rmse": rmse_post,
                "rmse_over_sigma": ratio,
                "rmse_truth_run": rmse_truth,
                "rmse_truth_over_sigma": {s: rmse_truth[s] / sig[s] for s in SERIES},
                "limit": cal.closing_rmse_factor,
                "pass": bool(all(v <= cal.closing_rmse_factor for v in ratio.values())),
                "series": series_vector(closing, grid),
            },
            "truth_series": series_vector(truth, grid),
            "predictive": predictive_summary(cfg, emu, oc.mcmc.samples, y, sigma, cal.mcmc.seed),
        }
    )
    summary["pass_recovery"] = bool(all(summary["contains_truth"].values()))
    summary["pass"] = bool(
        summary["pass_recovery"]
        and summary["closing_loop"]["pass"]
        and summary.get("grid", {}).get("agreement_pass", True)
        and oc.mcmc.converged
    )
    out = paths.exp("e3")
    write_json(out / f"e3_{backend}.json", summary)
    save_posterior(out / f"posterior_{backend}_{mode}.npz", oc)
    log.info("E3: %s", {k: summary[k] for k in ("contains_truth", "pass")})
    return summary


def save_posterior(path, oc: CalibrationOutcome) -> None:
    kw: dict[str, Any] = {"samples": oc.mcmc.samples}
    if oc.grid is not None:
        kw.update(axis0=oc.grid.axes[0], axis1=oc.grid.axes[1], density=oc.grid.density)
    np.savez_compressed(path, **kw)
