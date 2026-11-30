"""The simulation campaign: training and holdout designs, synthetic truths, snapshots."""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from typing import Any

import numpy as np

from pcmcal.config import Config
from pcmcal.design import holdout_design, training_design
from pcmcal.experiments.common import Paths, jobs, make_simulator, write_json
from pcmcal.runner import BatchOutcome, Job
from pcmcal.simulators.base import SimResult

log = logging.getLogger(__name__)


def truth_theta(cfg: Config, mode: str) -> tuple[float, ...]:
    """The synthetic-truth parameters of a mode (E3 / E4)."""
    c = cfg.calibration
    return tuple(c.theta_true_melting if mode == "melting" else c.theta_true_solidification)


def snapshot_thetas(cfg: Config) -> list[tuple[float, float]]:
    """(log10Cu, dTm) points for the liquid-fraction snapshot figure (melting)."""
    return [(cu, cfg.snapshots.dTm) for cu in cfg.snapshots.log10Cu]


def write_designs(cfg: Config, paths: Paths) -> dict[str, np.ndarray]:
    out = {"train": training_design(cfg), "holdout": holdout_design(cfg)}
    paths.processed.mkdir(parents=True, exist_ok=True)
    for name, X in out.items():
        with (paths.processed / f"design_{name}.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(cfg.param_names)
            w.writerows(X.tolist())
    return out


@dataclass(frozen=True)
class Labelled:
    label: str
    job: Job


def campaign_jobs(cfg: Config, paths: Paths, backend: str) -> list[Labelled]:
    """All campaign runs, longest (solidification) first."""
    sim = make_simulator(cfg, paths, backend)
    d = write_designs(cfg, paths)
    out: list[Labelled] = []
    for mode in ("solidification", "melting"):
        out.append(Labelled("truth", Job(sim, truth_theta(cfg, mode), mode)))
        for label in ("train", "holdout"):
            out += [Labelled(label, Job(sim, tuple(map(float, th)), mode)) for th in d[label]]
    if backend == "openfoam":
        out += [
            Labelled("snapshot", Job(sim, th, "melting", (("snapshots", True),)))
            for th in snapshot_thetas(cfg)
        ]
    return out


def run(cfg: Config, paths: Paths, backend: str) -> BatchOutcome:
    """Run (or load from cache) every campaign run and write an index and summary CSV."""
    labelled = campaign_jobs(cfg, paths, backend)
    outcome = jobs(cfg, paths, [lj.job for lj in labelled])
    index: list[dict[str, Any]] = []
    for lj, r in zip(labelled, outcome.results, strict=True):
        index.append(
            {
                "label": lj.label,
                "mode": lj.job.mode,
                "theta": list(lj.job.theta),
                "ok": r is not None,
                "key": r.key if r is not None else lj.job.sim.cache_key(lj.job.theta, lj.job.mode),
                "t90_s": r.t90 if r is not None else None,
                "wall_time_s": r.wall_time if r is not None else None,
                "energy_rel_error": r.extra.get("energy_rel_error") if r is not None else None,
            }
        )
    write_json(
        paths.processed / f"campaign_{backend}.json",
        {"runs": index, "failures": outcome.failures, "success_fraction": outcome.success_fraction},
    )
    with (paths.processed / f"runs_summary_{backend}.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["label", "mode", *cfg.param_names, "t90_s", "wall_time_s", "energy_rel_error"])
        for e in index:
            w.writerow(
                [
                    e["label"],
                    e["mode"],
                    *e["theta"],
                    e["t90_s"],
                    e["wall_time_s"],
                    e["energy_rel_error"],
                ]
            )
    log.info("campaign: %d runs, success fraction %.3f", len(index), outcome.success_fraction)
    return outcome


def collect(sim: Any, thetas: np.ndarray, mode: str) -> tuple[np.ndarray, list[SimResult]]:
    """Results for the rows of ``thetas`` that are available.

    For a cached backend, only cache hits are returned (failed or missing runs
    are skipped); the analytic backend is evaluated directly. Returns the kept
    (n_ok, d) thetas and their results.
    """
    keep, res = [], []
    for th in np.atleast_2d(thetas):
        if hasattr(sim, "cache"):
            r = sim.cache.get(sim.cache_key(th, mode))
        else:
            r = sim.run(th, mode)
        if r is not None:
            keep.append(th)
            res.append(r)
    return np.array(keep).reshape(-1, np.atleast_2d(thetas).shape[1]), res
