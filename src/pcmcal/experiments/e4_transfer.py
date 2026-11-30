"""E4: melting-to-solidification transfer with a synthetic model discrepancy.

This is an illustrative synthetic scenario. The solidification "reality" uses
a wider mushy range than the melting "reality" (theta_s* vs theta_m*), a
simple stand-in for mode-dependent effective parameters. It does not show the
physical cause of any real discrepancy.

Steps: (1) reuse the E3 melting posterior; (2) push it through the
solidification emulator and check it against the solidification data;
(3) calibrate on the solidification data alone.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from pcmcal.calibration import calibrate
from pcmcal.config import Config
from pcmcal.experiments.campaign import truth_theta
from pcmcal.experiments.common import Paths, write_json
from pcmcal.experiments.e1_emulator import load_emulator
from pcmcal.experiments.e3_twin import (
    observations,
    outcome_dict,
    predictive_summary,
    run_cfd,
    save_posterior,
    series_vector,
)

log = logging.getLogger(__name__)


def rel_error(pred: float, ref: float) -> float:
    return (pred - ref) / ref


def run(cfg: Config, paths: Paths, backend: str) -> dict[str, Any]:
    mode = "solidification"
    cal = cfg.calibration
    grid, truth, y, sigma = observations(cfg, paths, backend, mode)
    emu_s = load_emulator(cfg, paths, backend, mode)
    melt = np.load(paths.exp("e3") / f"posterior_{backend}_melting.npz")
    melt_samples = melt["samples"]
    melt_mean = melt_samples.mean(axis=0)

    # (2) Transfer: melting posterior through the solidification emulator and CFD.
    pred_transfer = predictive_summary(cfg, emu_s, melt_samples, y, sigma, cal.mcmc.seed)
    cfd_transfer = run_cfd(cfg, paths, backend, melt_mean, mode)

    # (3) Separate calibration on solidification data.
    oc = calibrate(emu_s, y, sigma, cfg.bounds, cal)
    theta_s = np.array(truth_theta(cfg, mode))
    recal = outcome_dict(cfg, oc, theta_s)
    pred_recal = predictive_summary(cfg, emu_s, oc.mcmc.samples, y, sigma, cal.mcmc.seed)
    post_mean = np.array([s[0] for s in oc.mcmc_summary])
    cfd_recal = run_cfd(cfg, paths, backend, post_mean, mode)

    t_ref = truth.t90
    out: dict[str, Any] = {
        "note": "Illustrative synthetic scenario; not evidence of a physical cause.",
        "mode": mode,
        "theta_true_melting": truth_theta(cfg, "melting"),
        "theta_true_solidification": theta_s,
        "sample_times_s": grid,
        "observations": y,
        "sigma": sigma,
        "truth_series": series_vector(truth, grid),
        "truth_t90_s": t_ref,
        "transfer": {
            "theta_melting_posterior_mean": melt_mean,
            "predictive": pred_transfer,
            "t90_emulator_mean_s": pred_transfer["t90_mean_s"],
            "t90_emulator_rel_error": rel_error(pred_transfer["t90_mean_s"], t_ref),
            "cfd_t90_s": cfd_transfer.t90,
            "cfd_t90_rel_error": rel_error(cfd_transfer.t90, t_ref),
            "cfd_series": series_vector(cfd_transfer, grid),
            "band_coverage": pred_transfer["band_coverage"],
            "flagged": bool(pred_transfer["band_coverage"] < cal.credible_mass - cal.ppc_slack),
        },
        "recalibration": {
            **recal,
            "predictive": pred_recal,
            "t90_emulator_mean_s": pred_recal["t90_mean_s"],
            "t90_emulator_rel_error": rel_error(pred_recal["t90_mean_s"], t_ref),
            "cfd_theta": post_mean,
            "cfd_t90_s": cfd_recal.t90,
            "cfd_t90_rel_error": rel_error(cfd_recal.t90, t_ref),
            "cfd_series": series_vector(cfd_recal, grid),
            "band_coverage": pred_recal["band_coverage"],
        },
        "ppc_flag_threshold": cal.credible_mass - cal.ppc_slack,
    }
    out["recalibration"]["pass_recovery"] = bool(all(recal["contains_truth"].values()))
    out["pass"] = bool(
        out["transfer"]["flagged"]
        and out["recalibration"]["pass_recovery"]
        and recal.get("grid", {}).get("agreement_pass", True)
    )
    d = paths.exp("e4")
    write_json(d / f"e4_{backend}.json", out)
    save_posterior(d / f"posterior_{backend}_{mode}.npz", oc)
    log.info(
        "E4: transfer t90 err %.1f%% coverage %.2f; recal contains truth %s",
        100 * out["transfer"]["cfd_t90_rel_error"],
        out["transfer"]["band_coverage"],
        recal["contains_truth"],
    )
    return out
