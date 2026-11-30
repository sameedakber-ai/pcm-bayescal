"""Parallel, resumable execution of simulation batches.

Each OpenFOAM run is an external serial process, so a thread pool is enough to
keep ``n_workers`` solver processes busy; the Python threads only wait on them.
A failed run is retried ``max_retries`` times and then recorded as failed. A
batch succeeds if at least ``min_success_fraction`` of its runs succeed.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from pcmcal.simulators.base import SimResult

log = logging.getLogger(__name__)


@dataclass
class BatchOutcome:
    """Results of a batch, in input order (None where a run failed)."""

    results: list[SimResult | None]
    failures: list[dict[str, Any]] = field(default_factory=list)

    @property
    def success_fraction(self) -> float:
        n = len(self.results)
        return 1.0 if n == 0 else sum(r is not None for r in self.results) / n

    def ok(self) -> list[SimResult]:
        return [r for r in self.results if r is not None]


class BatchFailedError(RuntimeError):
    pass


def _run_one(
    sim: Any, theta: np.ndarray, mode: str, retries: int, run_log_dir: Path | None, kwargs: dict
) -> SimResult:
    key = sim.cache_key(theta, mode)
    handler: logging.Handler | None = None
    if run_log_dir is not None:
        d = run_log_dir / key
        d.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(d / "pcmcal.log")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        tid = threading.get_ident()
        handler.addFilter(lambda rec: rec.thread == tid)
        logging.getLogger("pcmcal").addHandler(handler)
    try:
        last: Exception | None = None
        for attempt in range(retries + 1):
            try:
                return sim.run(theta, mode, **kwargs)
            except Exception as exc:
                last = exc
                log.warning("run %s attempt %d failed: %s", key, attempt + 1, exc)
        assert last is not None
        raise last
    finally:
        if handler is not None:
            logging.getLogger("pcmcal").removeHandler(handler)
            handler.close()


@dataclass(frozen=True)
class Job:
    """One simulation request: backend, parameter vector, mode and run options."""

    sim: Any
    theta: tuple[float, ...]
    mode: str
    kwargs: tuple[tuple[str, Any], ...] = ()


def run_jobs(
    jobs: Sequence[Job],
    n_workers: int,
    retries: int,
    min_success_fraction: float,
    run_log_dir: Path | None = None,
) -> BatchOutcome:
    """Run heterogeneous jobs concurrently on ``n_workers``; results in input order.

    Cache hits return immediately. Raises BatchFailedError if fewer than
    ``min_success_fraction`` of the jobs succeed.
    """
    results: list[SimResult | None] = [None] * len(jobs)
    failures: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, n_workers)) as pool:
        futs = {
            pool.submit(
                _run_one, j.sim, np.asarray(j.theta), j.mode, retries, run_log_dir, dict(j.kwargs)
            ): i
            for i, j in enumerate(jobs)
        }
        for done, fut in enumerate(as_completed(futs), start=1):
            i = futs[fut]
            j = jobs[i]
            try:
                results[i] = fut.result()
                log.info("[%d/%d] %s theta=%s done", done, len(jobs), j.mode, list(j.theta))
            except Exception as exc:
                path = getattr(exc, "log_path", None)
                failures.append(
                    {
                        "index": i,
                        "theta": list(j.theta),
                        "mode": j.mode,
                        "error": str(exc),
                        "log": str(path),
                    }
                )
                log.error("[%d/%d] %s theta=%s FAILED: %s", done, len(jobs), j.mode, j.theta, exc)
    outcome = BatchOutcome(results=results, failures=failures)
    if outcome.success_fraction < min_success_fraction:
        raise BatchFailedError(
            f"only {outcome.success_fraction:.0%} of {len(jobs)} runs succeeded: {failures}"
        )
    return outcome


def run_batch(
    sim: Any,
    thetas: Sequence[Sequence[float]] | np.ndarray,
    mode: str,
    n_workers: int,
    retries: int,
    min_success_fraction: float,
    run_log_dir: Path | None = None,
    **kwargs: Any,
) -> BatchOutcome:
    """Run one backend at every row of an (n, d) theta array for one mode."""
    arr = np.atleast_2d(np.asarray(thetas, dtype=float))
    jobs = [Job(sim, tuple(map(float, th)), mode, tuple(kwargs.items())) for th in arr]
    return run_jobs(jobs, n_workers, retries, min_success_fraction, run_log_dir)
