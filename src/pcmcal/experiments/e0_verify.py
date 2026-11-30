"""E0: solver verification.

1. 1D two-phase Stefan problem against the Neumann solution (conduction only).
2. Three-mesh check of melting t90 at mid-range theta, Richardson-style summary.
3. Energy balance of the production-mesh cavity run.
4. End-time sizing: long runs at the four corners of the parameter box.
"""

from __future__ import annotations

import dataclasses
import itertools
import logging
import math
from typing import Any

import numpy as np

from pcmcal.config import Config
from pcmcal.experiments.common import Paths, jobs, make_simulator, write_json
from pcmcal.runner import Job
from pcmcal.simulators.openfoam import CaseVariant
from pcmcal.verification import choose_mesh, mesh_study, neumann_front, neumann_lambda

log = logging.getLogger(__name__)


def stefan_reference(cfg: Config) -> tuple[float, float]:
    """(lambda, diffusivity) of the Neumann solution for the configured Stefan case."""
    s, pcm = cfg.stefan, cfg.pcm
    ste_l = pcm.cp * (s.T_wall_C - pcm.T_melt_C) / pcm.latent_heat
    ste_s = pcm.cp * (pcm.T_melt_C - s.T_init_C) / pcm.latent_heat
    return neumann_lambda(ste_l, ste_s), pcm.diffusivity


def required_end_time(t90s: list[float], margin: float, round_to: float) -> float:
    """Smallest multiple of ``round_to`` that is >= margin * max(t90s); inf if any is NaN."""
    if any(math.isnan(t) for t in t90s):
        return math.inf
    return math.ceil(margin * max(t90s) / round_to) * round_to


def corners(cfg: Config) -> list[tuple[float, ...]]:
    """The 2^d corners of the parameter box."""
    return [tuple(c) for c in itertools.product(*cfg.bounds)]


def run(cfg: Config, paths: Paths) -> dict[str, Any]:
    out = paths.exp("e0")
    v = cfg.verification
    stefan_sim = make_simulator(cfg, paths, variant=CaseVariant(kind="stefan"))
    mesh_names = list(cfg.cavity.meshes)
    probe_end = v.probe_end_time
    mesh_sims = {
        m: make_simulator(cfg, paths, variant=CaseVariant(mesh=m, end_time=v.mesh_end_time))
        for m in mesh_names
    }
    theta_stefan = (cfg.stefan.log10Cu, cfg.stefan.dTm)
    theta_mid = tuple(v.theta_mid)

    dt_sims = [
        make_simulator(
            dataclasses.replace(cfg, stefan=dataclasses.replace(cfg.stefan, max_delta_t=dt)),
            paths,
            variant=CaseVariant(kind="stefan"),
        )
        for dt in cfg.stefan.dt_study
    ]

    # One batch: mesh check (longest first), corner runs on the configured production
    # mesh, the Stefan problem and its time-step study. The corner runs assume the
    # configured production mesh; E0 fails if the mesh check chooses another one.
    corner_thetas = corners(cfg)
    corner_jobs = []
    for mode in cfg.modes:
        sim = make_simulator(
            cfg,
            paths,
            variant=CaseVariant(mesh=cfg.cavity.production_mesh, end_time=probe_end[mode]),
        )
        corner_jobs += [Job(sim, th, mode) for th in corner_thetas]
    n_mesh = len(mesh_names)
    stage = (
        [Job(mesh_sims[m], theta_mid, "melting") for m in reversed(mesh_names)]
        + corner_jobs
        + [Job(stefan_sim, theta_stefan, "melting")]
        + [Job(s, theta_stefan, "melting") for s in dt_sims]
    )
    res_all = jobs(cfg, paths, stage)
    if res_all.failures:
        log.error("E0 runs failed: %s", res_all.failures)
    mesh_res = list(reversed(res_all.results[:n_mesh]))
    corner_res = res_all.results[n_mesh : n_mesh + len(corner_jobs)]
    stefan_res = res_all.results[n_mesh + len(corner_jobs)]
    dt_res = res_all.results[n_mesh + len(corner_jobs) + 1 :]
    if any(r is None for r in [*mesh_res, stefan_res, *dt_res]):
        raise RuntimeError(f"E0 verification runs failed: {res_all.failures}")

    lam, alpha = stefan_reference(cfg)
    t_check = np.array(cfg.stefan.check_times)
    s_num = np.array(stefan_res.extra["front_position_m"])
    s_ref = neumann_front(t_check, lam, alpha)
    stefan_err = (s_num - s_ref) / s_ref  # signed; negative means the front lags
    stefan = {
        "lambda": lam,
        "check_times_s": t_check,
        "front_numerical_m": s_num,
        "front_analytic_m": s_ref,
        "rel_error": stefan_err,
        "max_rel_error": float(np.abs(stefan_err).max()),
        "tolerance": cfg.stefan.tolerance,
        "pass": bool(np.abs(stefan_err).max() <= cfg.stefan.tolerance),
        "n_cells": cfg.stefan.n_cells,
        "dx_m": cfg.stefan.length / cfg.stefan.n_cells,
        "wall_time_s": stefan_res.wall_time,
        "times_s": stefan_res.times,
        "front_series_m": stefan_res.fl * cfg.stefan.length,
        "energy_rel_error": stefan_res.extra["energy_rel_error"],
        "max_delta_t_s": cfg.stefan.max_delta_t,
        "dt_study": [
            {
                "max_delta_t_s": dt,
                "rel_error": (np.array(r.extra["front_position_m"]) - s_ref) / s_ref,
            }
            for dt, r in zip(cfg.stefan.dt_study, dt_res, strict=True)
        ],
    }

    t90s = tuple(r.t90 for r in mesh_res)
    n_cells = [cfg.cavity.meshes[m] for m in mesh_names]
    ratio = n_cells[2] / n_cells[1]
    study = mesh_study(t90s, ratio)
    chosen_idx = choose_mesh(study.rel_diff, v.mesh_tolerance)
    chosen = mesh_names[chosen_idx] if chosen_idx is not None else None
    mesh = {
        "meshes": dict(zip(mesh_names, n_cells, strict=True)),
        "theta": theta_mid,
        "t90_s": t90s,
        "ratio": ratio,
        "rel_diff_coarse_medium": study.rel_diff[0],
        "rel_diff_medium_fine": study.rel_diff[1],
        "observed_order": study.observed_order,
        "richardson_t90_s": study.extrapolated,
        "gci_fine": study.gci_fine,
        "tolerance": v.mesh_tolerance,
        "chosen": chosen,
        "configured": cfg.cavity.production_mesh,
        "pass": chosen is not None,
        "config_consistent": chosen == cfg.cavity.production_mesh,
        "wall_time_s": [r.wall_time for r in mesh_res],
        "n_steps": [r.extra["n_steps"] for r in mesh_res],
        "series": {
            m: {"times_s": r.times, "fl": r.fl} for m, r in zip(mesh_names, mesh_res, strict=True)
        },
    }

    prod_idx = mesh_names.index(cfg.cavity.production_mesh)
    e_err = mesh_res[prod_idx].extra["energy_rel_error"]
    energy = {
        "run": f"melting, {cfg.cavity.production_mesh} mesh, theta={list(theta_mid)}",
        "q_in_J": mesh_res[prod_idx].extra["energy_q_in_J"],
        "de_sensible_J": mesh_res[prod_idx].extra["energy_de_sensible_J"],
        "de_latent_J": mesh_res[prod_idx].extra["energy_de_latent_J"],
        "rel_error": e_err,
        "tolerance": v.energy_tolerance,
        "pass": bool(abs(e_err) <= v.energy_tolerance),
        "max_abs_rel_error_all_meshes": max(abs(r.extra["energy_rel_error"]) for r in mesh_res),
    }

    end_info: dict[str, Any] = {}
    k = 0
    for mode in cfg.modes:
        rs = corner_res[k : k + len(corner_thetas)]
        k += len(corner_thetas)
        t90c = [r.t90 if r is not None else math.nan for r in rs]
        req = required_end_time(t90c, v.end_time_margin, v.end_time_round)
        end_info[mode] = {
            "corners": corner_thetas,
            "corner_t90_s": t90c,
            "probe_end_time_s": probe_end[mode],
            "required_end_time_s": req,
            "configured_end_time_s": cfg.mode(mode).end_time,
            "pass": bool(cfg.mode(mode).end_time >= req),
            "corner_wall_time_s": [r.wall_time if r is not None else None for r in rs],
            "corner_energy_rel_error": [
                r.extra["energy_rel_error"] if r is not None else None for r in rs
            ],
        }

    summary = {
        "stefan": stefan,
        "mesh": mesh,
        "energy": energy,
        "end_time": end_info,
        "pass": bool(
            stefan["pass"]
            and mesh["pass"]
            and mesh["config_consistent"]
            and energy["pass"]
            and all(e["pass"] for e in end_info.values())
        ),
    }
    write_json(out / "e0.json", summary)
    log.info(
        "E0: Stefan max err %.3f%%, mesh rel diffs %s chosen %s, energy err %.2e, ends %s",
        100 * stefan["max_rel_error"],
        study.rel_diff,
        chosen,
        e_err,
        {m: e["required_end_time_s"] for m, e in end_info.items()},
    )
    return summary
