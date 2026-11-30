"""E1: emulator fitting, holdout validation and adaptive refinement (per mode)."""

from __future__ import annotations

import logging
import pickle
import time
from typing import Any

import numpy as np

from pcmcal.config import Config
from pcmcal.design import candidate_points, holdout_design, scale_to_unit, training_design
from pcmcal.emulator import SERIES, Emulator, fit_emulator, nrmse, r2_score, series_scores
from pcmcal.experiments.campaign import collect
from pcmcal.experiments.common import Paths, batch, make_simulator, read_json, write_json
from pcmcal.postprocess import sample_times
from pcmcal.simulators.base import SimResult

log = logging.getLogger(__name__)

MODES = ("melting", "solidification")


def dataset(results: list[SimResult], grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Series-major targets Y (n, 4K) on ``grid`` and t90 (n,) from simulation results."""
    Y = np.array([np.concatenate([r.signals(grid)[s] for s in SERIES]) for r in results])
    t90 = np.array([r.t90 for r in results])
    return Y, t90


def holdout_scores(
    cfg: Config, emu: Emulator, Y: np.ndarray, t90: np.ndarray, Xh: np.ndarray
) -> dict[str, Any]:
    """Gate metrics on the holdout: R^2 and NRMSE for t90 and each series."""
    g = cfg.emulator.gate
    mu, _ = emu.predict_series(Xh)
    pred = emu.split(mu)
    true = emu.split(Y)
    out: dict[str, Any] = {}
    for s in SERIES:
        kind = "fl" if s == "fl" else "T"
        out[s] = series_scores(true[s], pred[s], cfg.emulator.degenerate_std[kind])
    ok = np.isfinite(t90)
    tmu, _ = emu.predict_t90(Xh[ok])
    out["t90"] = {
        "r2": r2_score(t90[ok], tmu),
        "nrmse": nrmse(t90[ok], tmu),
        "rmse_s": float(np.sqrt(np.mean((t90[ok] - tmu) ** 2))),
        "n": int(ok.sum()),
    }
    checks = [out["t90"]["r2"] >= g.r2_min, out["t90"]["nrmse"] <= g.nrmse_max]
    for s in SERIES:
        checks += [out[s]["r2_time_avg"] >= g.r2_min, out[s]["nrmse"] <= g.nrmse_max]
    out["pass"] = bool(all(checks))
    return out


def select_refinement(cfg: Config, emu: Emulator, X_existing: np.ndarray, seed: int) -> np.ndarray:
    """Greedy max-variance batch of ``n_add`` points from random candidates.

    The score is the summed standardised predictive variance of all series
    outputs plus that of t90. Points closer than ``min_separation`` (unit-cube
    distance) to an already chosen or existing point are skipped.
    """
    a = cfg.emulator.adaptive
    C = candidate_points(cfg, a.n_candidates, seed)
    _, var = emu.predict_series(C)
    _, tvar = emu.predict_t90(C)
    score = np.sum(var / emu.series.col_scale**2, axis=1) + tvar / emu.t90.y_std**2
    chosen: list[np.ndarray] = []
    taken = list(scale_to_unit(X_existing, cfg.bounds))
    for i in np.argsort(score)[::-1]:
        u = scale_to_unit(C[i : i + 1], cfg.bounds)[0]
        if all(np.linalg.norm(u - t) >= a.min_separation for t in taken):
            chosen.append(C[i])
            taken.append(u)
        if len(chosen) == a.n_add:
            break
    return np.array(chosen)


def emulator_timing(cfg: Config, emu: Emulator) -> dict[str, float]:
    """Wall time per emulator evaluation (all series + t90), single-point and batched."""
    rng = np.random.default_rng(0)
    lo = np.array([b[0] for b in cfg.bounds])
    hi = np.array([b[1] for b in cfg.bounds])
    pts = lo + rng.random((cfg.emulator.timing_n_eval, len(lo))) * (hi - lo)
    t0 = time.perf_counter()
    for i in range(cfg.emulator.timing_n_single):
        emu.predict_series(pts[i : i + 1])
        emu.predict_t90(pts[i : i + 1])
    single = (time.perf_counter() - t0) / cfg.emulator.timing_n_single
    t0 = time.perf_counter()
    emu.predict_series(pts)
    emu.predict_t90(pts)
    batched = (time.perf_counter() - t0) / len(pts)
    return {"single_point_s": single, "batched_per_point_s": batched}


def _emu_path(paths: Paths, backend: str, mode: str):
    return paths.exp("e1") / f"emulator_{backend}_{mode}.pkl"


def training_set_path(paths: Paths, backend: str, mode: str):
    return paths.exp("e1") / f"training_{backend}_{mode}.json"


def load_emulator(cfg: Config, paths: Paths, backend: str, mode: str) -> Emulator:
    """Load the final E1 emulator for a mode, refitting it if the pickle is stale or absent."""
    ts = read_json(training_set_path(paths, backend, mode))
    keys = ts["keys"]
    p = _emu_path(paths, backend, mode)
    if p.exists():
        with p.open("rb") as fh:
            stored = pickle.load(fh)
        if stored["keys"] == keys:
            return stored["emulator"]
    sim = make_simulator(cfg, paths, backend)
    X, res = collect(sim, np.array(ts["thetas"]), mode)
    grid = sample_times(cfg.mode(mode).end_time, cfg.emulator.n_times)
    Y, t90 = dataset(res, grid)
    emu = fit_emulator(mode, grid, X, Y, t90, cfg.bounds, cfg.emulator)
    with p.open("wb") as fh:
        pickle.dump({"keys": keys, "emulator": emu}, fh)
    return emu


def run_mode(cfg: Config, paths: Paths, backend: str, mode: str) -> dict[str, Any]:
    sim = make_simulator(cfg, paths, backend)
    grid = sample_times(cfg.mode(mode).end_time, cfg.emulator.n_times)
    X, res = collect(sim, training_design(cfg), mode)
    Xh, res_h = collect(sim, holdout_design(cfg), mode)
    n_design_ok = len(X)
    Yh, t90h = dataset(res_h, grid)
    rounds = []
    for rnd in range(cfg.emulator.adaptive.max_rounds + 1):
        Y, t90 = dataset(res, grid)
        emu = fit_emulator(mode, grid, X, Y, t90, cfg.bounds, cfg.emulator)
        scores = holdout_scores(cfg, emu, Yh, t90h, Xh)
        rounds.append({"round": rnd, "n_train": len(X), "scores": scores})
        log.info("E1 %s round %d n=%d pass=%s", mode, rnd, len(X), scores["pass"])
        if scores["pass"] or rnd == cfg.emulator.adaptive.max_rounds:
            break
        new = select_refinement(cfg, emu, X, cfg.emulator.adaptive.seed + rnd)
        batch(cfg, paths, sim, new, mode)
        X_new, res_new = collect(sim, new, mode)
        X = np.vstack([X, X_new])
        res = res + res_new
    keys = [r.key for r in res]
    write_json(
        training_set_path(paths, backend, mode),
        {"thetas": X, "keys": keys, "n_design": n_design_ok},
    )
    with _emu_path(paths, backend, mode).open("wb") as fh:
        pickle.dump({"keys": keys, "emulator": emu}, fh)

    mu_h, var_h = emu.predict_series(Xh)
    t_mu, t_var = emu.predict_t90(Xh)
    wall = [r.wall_time for r in res + res_h]
    timing = emulator_timing(cfg, emu)
    med = float(np.median(wall))
    return {
        "mode": mode,
        "sample_times_s": grid,
        "n_train_final": len(X),
        "n_holdout": len(Xh),
        "n_refinement_rounds": len(rounds) - 1,
        "n_pca_components": emu.series.n_components,
        "pca_explained": emu.series.explained,
        "rounds": rounds,
        "pass": rounds[-1]["scores"]["pass"],
        "final_scores": rounds[-1]["scores"],
        "kernels": {
            "t90": str(emu.t90.gp.kernel_),
            "components": [str(g.kernel_) for g in emu.series.gps],
        },
        "fit_seconds": emu.fit_seconds,
        "cfd_wall_time_median_s": med,
        "cfd_wall_time_range_s": [float(np.min(wall)), float(np.max(wall))],
        "emulator_time": timing,
        "speedup_single_point": med / timing["single_point_s"],
        "speedup_batched": med / timing["batched_per_point_s"],
        "train_thetas": X,
        "train_t90_s": np.array([r.t90 for r in res]),
        "holdout": {
            "thetas": Xh,
            "t90_cfd_s": t90h,
            "t90_pred_s": t_mu,
            "t90_pred_sd_s": np.sqrt(t_var),
            "series_cfd": Yh,
            "series_pred": mu_h,
            "series_pred_sd": np.sqrt(var_h),
        },
        "t90_reached_fraction_design": float(
            np.mean(np.isfinite([r.t90 for r in res[:n_design_ok] + res_h]))
        ),
    }


def run(cfg: Config, paths: Paths, backend: str) -> dict[str, Any]:
    out = {mode: run_mode(cfg, paths, backend, mode) for mode in MODES}
    out["pass"] = all(out[m]["pass"] for m in MODES)
    write_json(paths.exp("e1") / f"e1_{backend}.json", out)
    return out
