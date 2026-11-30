"""End-to-end pipeline on the analytic backend through the CLI (must finish in < 2 min)."""

import json
import time

from typer.testing import CliRunner

from pcmcal.cli import app


def test_end_to_end_analytic(fast_cfg_path, tmp_path):
    runner = CliRunner()
    t0 = time.perf_counter()
    for cmd in ("simulate", "emulate", "sensitivity", "calibrate", "report"):
        res = runner.invoke(
            app,
            [cmd, "--config", str(fast_cfg_path), "--root", str(tmp_path), "--backend", "analytic"],
        )
        assert res.exit_code == 0, (cmd, res.output, res.exception)
    elapsed = time.perf_counter() - t0
    summary = json.loads((tmp_path / "results" / "summary.json").read_text())
    assert summary["backend"] == "analytic"
    gates = {g["gate"]: g["pass"] for g in summary["gates"]}
    assert gates["True log10Cu inside 90% interval"]
    assert gates["True dTm inside 90% interval"]
    assert gates["Re-calibration: true dTm inside 90% interval"]
    figs = {p.name for p in (tmp_path / "results" / "figures").glob("*.png")}
    assert {
        "fig4_emulator.png",
        "fig5_sensitivity.png",
        "fig6_posterior.png",
        "fig7_transfer.png",
    } <= figs
    # The analytic backend must never write the repository documents.
    assert not (tmp_path / "docs" / "RESULTS_SUMMARY.md").exists()
    assert elapsed < 120, f"integration test took {elapsed:.0f} s"
