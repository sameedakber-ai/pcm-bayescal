"""Shared paths, backend factory and JSON helpers for the experiment drivers."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from pcmcal.cache import ResultCache
from pcmcal.config import Config
from pcmcal.runner import BatchOutcome, run_batch, run_jobs
from pcmcal.simulators.analytic import AnalyticSimulator
from pcmcal.simulators.openfoam import CaseVariant, OpenFOAMSimulator

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class Paths:
    """Filesystem layout of a pipeline run, rooted at ``root``."""

    root: Path

    @property
    def runs(self) -> Path:
        return self.root / "runs"

    @property
    def processed(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def cache(self) -> Path:
        return self.processed / "cache"

    @property
    def snapshots(self) -> Path:
        return self.processed / "snapshots"

    @property
    def results(self) -> Path:
        return self.root / "results"

    def exp(self, name: str) -> Path:
        p = self.results / name
        p.mkdir(parents=True, exist_ok=True)
        return p


def make_simulator(
    cfg: Config,
    paths: Paths,
    backend: str = "openfoam",
    variant: CaseVariant | None = None,
    template_root: Path | None = None,
) -> Any:
    """Construct a backend. ``template_root`` defaults to the repository root."""
    if backend == "analytic":
        return AnalyticSimulator(cfg)
    if backend == "openfoam":
        return OpenFOAMSimulator(
            cfg,
            repo_root=template_root or REPO_ROOT,
            runs_dir=paths.runs,
            cache=ResultCache(paths.cache / (variant.kind if variant else "cavity")),
            variant=variant,
            snapshot_dir=paths.snapshots,
        )
    raise ValueError(f"unknown backend {backend!r}")


def batch(cfg: Config, paths: Paths, sim: Any, thetas: np.ndarray, mode: str, **kw: Any):
    """Run a batch with the configured worker count, retries and success threshold."""
    of = cfg.openfoam
    return run_batch(
        sim, thetas, mode, of.n_workers, of.max_retries, of.min_success_fraction, paths.runs, **kw
    )


def jobs(cfg: Config, paths: Paths, job_list: list) -> BatchOutcome:
    of = cfg.openfoam
    return run_jobs(job_list, of.n_workers, of.max_retries, of.min_success_fraction, paths.runs)


def _clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, np.bool_ | bool):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating | float):
        f = float(obj)
        return None if math.isnan(f) or math.isinf(f) else f
    return obj


def write_json(path: Path, obj: Any) -> Path:
    """Write ``obj`` as indented JSON (NaN becomes null)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(obj), indent=2, sort_keys=False) + "\n")
    return path


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text())


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
