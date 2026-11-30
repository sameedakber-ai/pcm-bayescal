"""Command-line interface: ``pcmcal <command>``.

Commands map onto the Makefile targets: verify (E0), design, simulate,
emulate (E1), sensitivity (E2), calibrate (E3, E4), report.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

import typer
from threadpoolctl import threadpool_limits

from pcmcal.config import Config, load_config
from pcmcal.experiments.common import REPO_ROOT, Paths, setup_logging

app = typer.Typer(add_completion=False, no_args_is_help=True)

ConfigOpt = Annotated[Path, typer.Option("--config", "-c", help="YAML configuration file")]
RootOpt = Annotated[Path, typer.Option("--root", help="output root (runs/, data/, results/)")]
BackendOpt = Annotated[
    str, typer.Option("--backend", help="openfoam (reported) or analytic (tests only)")
]

DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


def _setup(config: Path, root: Path) -> tuple[Config, Paths]:
    setup_logging(logging.INFO)
    # The linear algebra here is on 32 x 32 matrices; multithreaded BLAS only adds
    # overhead and competes with the concurrent OpenFOAM processes.
    threadpool_limits(1)
    return load_config(config), Paths(root.resolve())


@app.command()
def verify(config: ConfigOpt = DEFAULT_CONFIG, root: RootOpt = REPO_ROOT) -> None:
    """E0: Stefan problem, mesh check, energy balance, end-time sizing."""
    from pcmcal.experiments import e0_verify

    cfg, paths = _setup(config, root)
    summary = e0_verify.run(cfg, paths)
    typer.echo(f"E0 pass: {summary['pass']}")


@app.command()
def design(config: ConfigOpt = DEFAULT_CONFIG, root: RootOpt = REPO_ROOT) -> None:
    """Write the training and holdout designs to data/processed/."""
    from pcmcal.experiments import campaign

    cfg, paths = _setup(config, root)
    campaign.write_designs(cfg, paths)


@app.command()
def simulate(
    config: ConfigOpt = DEFAULT_CONFIG,
    root: RootOpt = REPO_ROOT,
    backend: BackendOpt = "openfoam",
) -> None:
    """Run the CFD campaign: designs, holdouts, synthetic truths and snapshot runs."""
    from pcmcal.experiments import campaign

    cfg, paths = _setup(config, root)
    campaign.run(cfg, paths, backend)


@app.command()
def emulate(
    config: ConfigOpt = DEFAULT_CONFIG,
    root: RootOpt = REPO_ROOT,
    backend: BackendOpt = "openfoam",
) -> None:
    """E1: fit and validate the GP emulators (with adaptive refinement if needed)."""
    from pcmcal.experiments import e1_emulator

    cfg, paths = _setup(config, root)
    e1_emulator.run(cfg, paths, backend)


@app.command()
def sensitivity(
    config: ConfigOpt = DEFAULT_CONFIG,
    root: RootOpt = REPO_ROOT,
    backend: BackendOpt = "openfoam",
) -> None:
    """E2: Sobol indices on the emulators."""
    from pcmcal.experiments import e2_sensitivity

    cfg, paths = _setup(config, root)
    e2_sensitivity.run(cfg, paths, backend)


@app.command()
def calibrate(
    config: ConfigOpt = DEFAULT_CONFIG,
    root: RootOpt = REPO_ROOT,
    backend: BackendOpt = "openfoam",
) -> None:
    """E3 (twin experiment) and E4 (melting-to-solidification transfer)."""
    from pcmcal.experiments import e3_twin, e4_transfer

    cfg, paths = _setup(config, root)
    e3_twin.run(cfg, paths, backend)
    e4_transfer.run(cfg, paths, backend)


@app.command()
def report(
    config: ConfigOpt = DEFAULT_CONFIG,
    root: RootOpt = REPO_ROOT,
    backend: BackendOpt = "openfoam",
) -> None:
    """Figures, results/summary.json, docs/RESULTS_SUMMARY.md and the README results table."""
    from pcmcal.experiments import report as report_mod

    cfg, paths = _setup(config, root)
    report_mod.run(cfg, paths, backend)


@app.command("check-docs")
def check_docs(config: ConfigOpt = DEFAULT_CONFIG, root: RootOpt = REPO_ROOT) -> None:
    """Fail if README or docs/RESULTS_SUMMARY.md numbers differ from results/summary.json."""
    from pcmcal.experiments import report as report_mod

    cfg, paths = _setup(config, root)
    problems = report_mod.check_docs(cfg, paths)
    for p in problems:
        typer.echo(f"MISMATCH: {p}")
    if problems:
        raise typer.Exit(code=1)
    typer.echo("README and RESULTS_SUMMARY match results/summary.json")


if __name__ == "__main__":
    app()
