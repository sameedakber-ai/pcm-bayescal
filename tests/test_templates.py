"""Template rendering puts theta into the right dictionary entries."""

import re

import pytest

from pcmcal.config import KELVIN_OFFSET
from pcmcal.simulators.openfoam import CaseVariant, build_context, render_case

from .conftest import REPO


def _entry(text: str, key: str) -> str:
    m = re.search(rf"^\s*{key}\s+([^;]+);", text, flags=re.MULTILINE)
    assert m, f"{key} not found"
    return m.group(1).strip()


@pytest.mark.parametrize("mode", ["melting", "solidification"])
def test_theta_reaches_fvmodels(cfg, tmp_path, mode):
    theta = (6.7, 3.0)
    ctx = build_context(cfg, theta, mode, CaseVariant(mesh="coarse"))
    render_case([REPO / "cases" / "cavity_template"], tmp_path, ctx)
    fv = (tmp_path / "constant" / "fvModels").read_text()
    tm = cfg.pcm.T_melt_C + KELVIN_OFFSET
    assert _entry(fv, "type") == "solidificationMelting"
    assert float(_entry(fv, "Tsol")) == pytest.approx(tm - 1.5)
    assert float(_entry(fv, "Tliq")) == pytest.approx(tm + 1.5)
    assert float(_entry(fv, "Cu")) == pytest.approx(10**6.7)
    assert float(_entry(fv, "L")) == pytest.approx(cfg.pcm.latent_heat)
    assert float(_entry(fv, "q")) == pytest.approx(cfg.phase_change.q)
    assert float(_entry(fv, "beta")) == pytest.approx(cfg.pcm.beta)


@pytest.mark.parametrize("mode", ["melting", "solidification"])
def test_boundary_and_initial_conditions(cfg, tmp_path, mode):
    m = cfg.mode(mode)
    ctx = build_context(cfg, (5.0, 1.0), mode, CaseVariant(mesh="coarse"))
    render_case([REPO / "cases" / "cavity_template"], tmp_path, ctx)
    T = (tmp_path / "0" / "T").read_text()
    assert float(_entry(T, "internalField   uniform")) == pytest.approx(m.T_init_C + KELVIN_OFFSET)
    wall = re.search(r"wallActive\s*\{[^}]*value\s+uniform\s+([^;]+);", T)
    assert float(wall.group(1)) == pytest.approx(m.T_wall_C + KELVIN_OFFSET)
    alpha = (tmp_path / "0" / "phaseChange:alpha1").read_text()
    assert float(_entry(alpha, "internalField   uniform")) == m.liquid_init
    assert not (tmp_path / "0" / "liquidFraction").exists()
    cd = (tmp_path / "system" / "controlDict").read_text()
    assert float(_entry(cd, "endTime")) == m.end_time
    n = cfg.cavity.meshes["coarse"]
    assert f"({n} {n} 1)" in (tmp_path / "system" / "blockMeshDict").read_text()


def test_stefan_overlay(cfg, tmp_path):
    ctx = build_context(cfg, (6.0, 0.1), "melting", CaseVariant(kind="stefan"))
    render_case(
        [REPO / "cases" / "cavity_template", REPO / "cases" / "stefan1d_template"], tmp_path, ctx
    )
    bm = (tmp_path / "system" / "blockMeshDict").read_text()
    assert f"({cfg.stefan.n_cells} 1 1)" in bm
    g = (tmp_path / "constant" / "g").read_text()
    assert "(0 -0.0 0)" in g or "(0 0.0 0)" in g


def test_undefined_variable_raises(cfg, tmp_path):
    ctx = build_context(cfg, (5.0, 1.0), "melting", CaseVariant(mesh="coarse"))
    del ctx["Cu"]
    with pytest.raises(Exception, match="Cu"):
        render_case([REPO / "cases" / "cavity_template"], tmp_path, ctx)
