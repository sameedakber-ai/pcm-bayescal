"""Shared fixtures. Tests use the analytic backend only; no OpenFOAM is needed."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import yaml
from threadpoolctl import threadpool_limits

from pcmcal.config import Config, load_config

threadpool_limits(1)  # same setting as the CLI

REPO = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def cfg() -> Config:
    return load_config(REPO / "configs" / "default.yaml")


def fast_overrides(raw: dict) -> dict:
    """Cheaper optimiser and sampler settings so the suite runs in a few minutes."""
    raw["emulator"]["n_restarts"] = 1
    raw["emulator"]["timing_n_eval"] = 200
    raw["emulator"]["timing_n_single"] = 20
    raw["sensitivity"]["n_base"] = 256
    raw["sensitivity"]["n_bootstrap"] = 20
    raw["calibration"]["mcmc"]["chunk"] = 1000
    raw["calibration"]["grid"]["n"] = 80
    raw["calibration"]["n_predictive"] = 100
    return raw


@pytest.fixture(scope="session")
def fast_cfg_path(tmp_path_factory) -> Path:
    raw = fast_overrides(yaml.safe_load((REPO / "configs" / "default.yaml").read_text()))
    p = tmp_path_factory.mktemp("cfg") / "fast.yaml"
    p.write_text(yaml.safe_dump(raw))
    return p


@pytest.fixture(scope="session")
def fast_cfg(fast_cfg_path) -> Config:
    return load_config(fast_cfg_path)


__all__ = ["FIXTURES", "REPO", "dataclasses"]
