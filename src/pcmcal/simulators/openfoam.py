"""OpenFOAM backend: render a case from a Jinja2 template, run it, parse the output.

Supported version: OpenFOAM 12 (openfoam.org), solver module ``fluid`` with the
``solidificationMelting`` fvModel. The keyword names used in the templates
(Tsol, Tliq, alpha1e, L, relax, thermoMode, rhoRef, beta, Cu, q) were checked
against ``src/fvModels/general/solidificationMelting/solidificationMelting.C``
of the installed version.
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jinja2
import numpy as np

from pcmcal.cache import ResultCache, canonical_theta, hash_files, hash_payload
from pcmcal.config import KELVIN_OFFSET, Config, to_dict
from pcmcal.postprocess import (
    crossing_time,
    dense_times,
    energy_balance,
    parse_probes,
    parse_scalar_field,
    parse_vol_field_value,
    parse_wall_heat_flux,
    resample,
)
from pcmcal.simulators.base import SimResult

log = logging.getLogger(__name__)

FIELD_ALPHA = "phaseChange:alpha1"
TEMPLATE_RENAMES = {"0/liquidFraction": f"0/{FIELD_ALPHA}"}
ACTIVE_PATCH = "wallActive"
PROBES = ("P1", "P2", "P3")
RUN_LOG = "pcmcal.log"


class SimulationError(RuntimeError):
    """A CFD run failed; ``log_path`` points to the solver log."""

    def __init__(self, message: str, log_path: Path) -> None:
        super().__init__(f"{message} (log: {log_path})")
        self.log_path = log_path


@dataclass(frozen=True)
class CaseVariant:
    """Which case to build.

    Attributes:
        kind: "cavity" (2D differentially heated cavity) or "stefan" (1D conduction).
        mesh: name of the cavity mesh in ``cfg.cavity.meshes`` (ignored for "stefan").
        end_time: override of the mode end time in s (None: use the config value).
    """

    kind: str = "cavity"
    mesh: str | None = None
    end_time: float | None = None


def theta_dict(cfg: Config, theta: np.ndarray | tuple[float, ...]) -> dict[str, float]:
    return {p.name: float(v) for p, v in zip(cfg.parameters, theta, strict=True)}


def build_context(
    cfg: Config, theta: np.ndarray | tuple[float, ...], mode: str, variant: CaseVariant
) -> dict[str, Any]:
    """All template values for one case (pure function).

    Temperatures are converted to K; Tsol and Tliq are centred on T_melt:
    Tsol = Tm - dTm/2, Tliq = Tm + dTm/2. Cu = 10**log10Cu in kg/(m^3 s).
    An optional third parameter ``Lscale`` multiplies the latent heat.
    """
    th = theta_dict(cfg, theta)
    pcm = cfg.pcm
    tm = pcm.T_melt_C + KELVIN_OFFSET
    latent = pcm.latent_heat * th.get("Lscale", 1.0)
    ctx: dict[str, Any] = {
        "solver_module": cfg.openfoam.solver_module,
        "density": pcm.density,
        "cp": pcm.cp,
        "viscosity": pcm.viscosity,
        "prandtl": pcm.prandtl,
        "mol_weight": pcm.mol_weight,
        "beta": pcm.beta,
        "latent_heat": latent,
        "T_sol": tm - 0.5 * th["dTm"],
        "T_liq": tm + 0.5 * th["dTm"],
        "Cu": 10.0 ** th["log10Cu"],
        "q": cfg.phase_change.q,
        "relax": cfg.phase_change.relax,
        "alpha1e": cfg.phase_change.alpha1e,
        "initial_delta_t": cfg.cavity.initial_delta_t,
        "max_courant": cfg.cavity.max_courant,
        "write_precision": cfg.cavity.write_precision,
        "p_ref": cfg.cavity.p_ref,
    }
    if variant.kind == "cavity":
        m = cfg.mode(mode)
        mesh = variant.mesh or cfg.cavity.production_mesh
        n = cfg.cavity.meshes[mesh]
        w, h, dz = cfg.cavity.width, cfg.cavity.height, cfg.cavity.depth
        end = variant.end_time if variant.end_time is not None else m.end_time
        fracs = cfg.cavity.snapshot_fractions
        ctx.update(
            width=w,
            height=h,
            depth=dz,
            nx=n,
            ny=round(n * h / w),
            gravity=cfg.gravity,
            momentum_predictor="yes",
            end_time=end,
            max_delta_t=cfg.cavity.max_delta_t,
            write_interval=end * (fracs[1] - fracs[0]),
            T_init=m.T_init_C + KELVIN_OFFSET,
            T_wall=m.T_wall_C + KELVIN_OFFSET,
            liquid_init=m.liquid_init,
            probes=[
                [fx * w, fy * h, 0.5 * dz] for fx, fy in (cfg.cavity.probes[k] for k in PROBES)
            ],
        )
    elif variant.kind == "stefan":
        s = cfg.stefan
        end = variant.end_time if variant.end_time is not None else s.end_time
        ctx.update(
            width=s.length,
            height=s.thickness,
            depth=s.thickness,
            nx=s.n_cells,
            ny=1,
            gravity=0.0,
            momentum_predictor="no",
            end_time=end,
            max_delta_t=s.max_delta_t,
            write_interval=end,
            T_init=s.T_init_C + KELVIN_OFFSET,
            T_wall=s.T_wall_C + KELVIN_OFFSET,
            liquid_init=0.0,
            probes=[[f * s.length, 0.5 * s.thickness, 0.5 * s.thickness] for f in (0.1, 0.2, 0.3)],
        )
    else:
        raise ValueError(f"unknown case kind {variant.kind!r}")
    return ctx


def template_files(template_dir: Path) -> list[Path]:
    return sorted(p for p in template_dir.rglob("*") if p.is_file())


def render_case(template_dirs: list[Path], out_dir: Path, context: dict[str, Any]) -> list[Path]:
    """Render every file of the template directories into ``out_dir``.

    Later directories overlay earlier ones (same relative path wins). Undefined
    template variables raise an error. Returns the rendered file paths.
    """
    env = jinja2.Environment(undefined=jinja2.StrictUndefined, keep_trailing_newline=True)
    sources: dict[str, Path] = {}
    for d in template_dirs:
        for p in template_files(d):
            sources[p.relative_to(d).as_posix()] = p
    written = []
    for rel, src in sorted(sources.items()):
        text = env.from_string(src.read_text()).render(**context)
        dest = out_dir / TEMPLATE_RENAMES.get(rel, rel)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text)
        written.append(dest)
    return written


class OpenFOAMSimulator:
    """Runs cases with OpenFOAM and caches parsed results.

    Args:
        cfg: configuration.
        repo_root: repository root (templates are read from ``cases/``).
        runs_dir: where raw run directories ``<key>/`` are created.
        cache: parsed-result cache.
        variant: which case to build (cavity mesh, Stefan problem, end-time override).
    """

    name = "openfoam"

    def __init__(
        self,
        cfg: Config,
        repo_root: Path,
        runs_dir: Path,
        cache: ResultCache,
        variant: CaseVariant | None = None,
        snapshot_dir: Path | None = None,
    ) -> None:
        self.cfg = cfg
        self.repo_root = Path(repo_root)
        self.runs_dir = Path(runs_dir)
        self.cache = cache
        self.variant = variant or CaseVariant()
        self.snapshot_dir = snapshot_dir

    # ---- pure helpers -------------------------------------------------
    @property
    def template_dirs(self) -> list[Path]:
        dirs = [self.repo_root / "cases" / "cavity_template"]
        if self.variant.kind == "stefan":
            dirs.append(self.repo_root / "cases" / "stefan1d_template")
        return dirs

    def cache_key(self, theta: np.ndarray | tuple[float, ...], mode: str) -> str:
        ctx = build_context(self.cfg, theta, mode, self.variant)
        files = [p for d in self.template_dirs for p in template_files(d)]
        payload = {
            "backend": self.name,
            "openfoam_version": self.cfg.openfoam.expected_version,
            "variant": self.variant.__dict__,
            "mode": mode,
            "theta": canonical_theta(theta),
            "context": ctx,
            "templates": hash_files(files),
            "n_dense": self.cfg.emulator.n_dense,
            "pcm": to_dict(self.cfg.pcm),
        }
        return hash_payload(payload)

    # ---- side effects ---------------------------------------------------
    def run(
        self, theta: np.ndarray | tuple[float, ...], mode: str, snapshots: bool = False
    ) -> SimResult:
        """Return the cached result or run the case. Raises SimulationError on failure."""
        key = self.cache_key(theta, mode)
        hit = self.cache.get(key)
        if hit is not None and (not snapshots or self._snapshot_path(key).exists()):
            log.info("cache hit %s %s theta=%s", key, mode, list(theta))
            return hit
        run_dir = self.runs_dir / key
        if hit is not None and snapshots and (run_dir / "log.foamRun").exists():
            self._extract_snapshots(run_dir, key)
            return hit
        result = self._resume(theta, mode, key, run_dir) or self._execute(theta, mode, key, run_dir)
        if snapshots:
            self._extract_snapshots(run_dir, key)
        self.cache.put(result)
        return result

    def _snapshot_path(self, key: str) -> Path:
        if self.snapshot_dir is None:
            raise ValueError("snapshot_dir is not set")
        return self.snapshot_dir / f"{key}.npz"

    def _resume(
        self, theta: np.ndarray | tuple[float, ...], mode: str, key: str, run_dir: Path
    ) -> SimResult | None:
        """Adopt a run directory left by an interrupted driver.

        The directory name is the content hash, so a run that finished (solver
        log ends with End) has exactly the requested inputs and is parsed
        instead of rerun. A run whose log is still being written (modified
        within ``stale_after_s``) is waited for. Returns None otherwise.
        """
        solver_log = run_dir / "log.foamRun"
        if not solver_log.exists():
            return None
        of = self.cfg.openfoam
        while "\nEnd" not in solver_log.read_text():
            if time.time() - solver_log.stat().st_mtime > of.stale_after_s:
                return None
            log.info("waiting for an in-progress run in %s", run_dir)
            time.sleep(of.poll_s)
        text = solver_log.read_text()
        clock = re.findall(r"ClockTime = ([0-9.eE+-]+) s", text)
        wall = float(clock[-1]) if clock else float("nan")
        log.info("adopting completed run %s", run_dir)
        ctx = build_context(self.cfg, theta, mode, self.variant)
        result = self._parse(run_dir, theta, mode, key, ctx, wall, text)
        result.extra["adopted_run_dir"] = True
        return result

    def _execute(
        self, theta: np.ndarray | tuple[float, ...], mode: str, key: str, run_dir: Path
    ) -> SimResult:
        run_dir.mkdir(parents=True, exist_ok=True)
        for old in run_dir.iterdir():  # clear a previous failed attempt, keep the run log
            if old.name == RUN_LOG:
                continue
            if old.is_dir():
                shutil.rmtree(old)
            else:
                old.unlink()
        ctx = build_context(self.cfg, theta, mode, self.variant)
        render_case(self.template_dirs, run_dir, ctx)
        cmd = (
            f"source {self.cfg.openfoam.bashrc} && "
            f'[ "$WM_PROJECT_VERSION" = "{self.cfg.openfoam.expected_version}" ] && '
            "blockMesh > log.blockMesh 2>&1 && foamRun > log.foamRun 2>&1"
        )
        log.info("running %s %s theta=%s in %s", self.variant.kind, mode, list(theta), run_dir)
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                ["bash", "-c", cmd],
                cwd=run_dir,
                timeout=self.cfg.openfoam.timeout_s,
                capture_output=True,
                text=True,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise SimulationError("timeout", run_dir / "log.foamRun") from exc
        wall = time.perf_counter() - t0
        (run_dir / "log.driver").write_text(proc.stdout + proc.stderr)
        solver_log = run_dir / "log.foamRun"
        if proc.returncode != 0:
            raise SimulationError(f"exit code {proc.returncode}", solver_log)
        text = solver_log.read_text()
        if "\nEnd" not in text:
            raise SimulationError("solver did not reach End", solver_log)
        return self._parse(run_dir, theta, mode, key, ctx, wall, text)

    def _parse(
        self,
        run_dir: Path,
        theta: np.ndarray | tuple[float, ...],
        mode: str,
        key: str,
        ctx: dict[str, Any],
        wall: float,
        log_text: str,
    ) -> SimResult:
        pp = run_dir / "postProcessing"
        t_v, cols = parse_vol_field_value((pp / "volAverages/0/volFieldValue.dat").read_text())
        fl_native = cols[f"volAverage({FIELD_ALPHA})"]
        T_avg = cols["volAverage(T)"]
        t_p, T_p, _ = parse_probes((pp / "probes/0/T").read_text())
        t_w, q_w = parse_wall_heat_flux(
            (pp / "wallHeatFlux/0/wallHeatFlux.dat").read_text(), ACTIVE_PATCH
        )
        end = float(ctx["end_time"])
        if abs(t_v[-1] - end) > 1e-6 * end:
            raise SimulationError(f"output ends at {t_v[-1]} s, expected {end} s", run_dir)
        volume = ctx["width"] * ctx["height"] * ctx["depth"]
        eb = energy_balance(
            t_w,
            q_w,
            t_v,
            T_avg,
            fl_native,
            volume,
            self.cfg.pcm.density,
            self.cfg.pcm.cp,
            ctx["latent_heat"],
        )
        if self.variant.kind == "cavity":
            m = self.cfg.mode(mode)
            threshold, rising = m.threshold, m.rising
        else:
            threshold, rising = 0.5, True
        t90 = crossing_time(t_v, fl_native, threshold, rising)
        grid = dense_times(end, self.cfg.emulator.n_dense)
        build = re.search(r"Build\s*:\s*(\S+)", log_text)
        n_steps = len(re.findall(r"^Time = ", log_text, flags=re.MULTILINE))
        extra = {
            "energy_q_in_J": eb.q_in,
            "energy_de_sensible_J": eb.de_sensible,
            "energy_de_latent_J": eb.de_latent,
            "energy_rel_error": eb.rel_error,
            "n_cells": int(ctx["nx"] * ctx["ny"]),
            "n_steps": n_steps,
            "openfoam_build": build.group(1) if build else "unknown",
            "variant": self.variant.__dict__,
            "native_samples": len(t_v),
        }
        if self.variant.kind == "stefan":
            extra["front_times"] = list(self.cfg.stefan.check_times)
            extra["front_position_m"] = [
                float(np.interp(t, t_v, fl_native)) * ctx["width"]
                for t in self.cfg.stefan.check_times
            ]
        return SimResult(
            theta=tuple(float(v) for v in theta),
            mode=mode,
            times=grid,
            fl=resample(t_v, fl_native, grid),
            T_probes=resample(t_p, T_p, grid) - KELVIN_OFFSET,
            t90=t90,
            wall_time=wall,
            backend=self.name,
            key=key,
            extra=extra,
        )

    def _extract_snapshots(self, run_dir: Path, key: str) -> Path:
        """Save liquid-fraction fields at the snapshot times as an (n_t, ny, nx) array.

        Cells of a single-block blockMesh are numbered x-fastest, so the field
        reshapes directly to (ny, nx) with row 0 at the bottom wall.
        """
        dirs = {}
        for p in run_dir.iterdir():
            try:
                t = float(p.name)
            except ValueError:
                continue
            if p.is_dir() and (p / FIELD_ALPHA).exists():
                dirs[t] = p
        n = self.cfg.cavity.meshes[self.variant.mesh or self.cfg.cavity.production_mesh]
        ny = round(n * self.cfg.cavity.height / self.cfg.cavity.width)
        end = max(dirs)
        times, fields = [], []
        for frac in self.cfg.cavity.snapshot_fractions:
            target = frac * end
            t = min(dirs, key=lambda x, target=target: abs(x - target))
            vals = parse_scalar_field((dirs[t] / FIELD_ALPHA).read_text())
            times.append(t)
            fields.append(vals.reshape(ny, n))
        out = self._snapshot_path(key)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, times=np.array(times), alpha=np.array(fields))
        return out
