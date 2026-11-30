"""Parsing of real OpenFOAM 12 output (fixtures) and t90 extraction."""

import math

import numpy as np
import pytest

from pcmcal.postprocess import (
    crossing_time,
    energy_balance,
    parse_probes,
    parse_scalar_field,
    parse_vol_field_value,
    parse_wall_heat_flux,
    resample,
    sample_times,
)

from .conftest import FIXTURES


def test_parse_vol_field_value():
    t, cols = parse_vol_field_value((FIXTURES / "volFieldValue.dat").read_text())
    assert t[0] == 0.0 and np.all(np.diff(t) > 0)
    assert set(cols) == {"volAverage(phaseChange:alpha1)", "volAverage(T)"}
    assert cols["volAverage(T)"][0] == pytest.approx(296.15)


def test_parse_probes():
    t, v, loc = parse_probes((FIXTURES / "probes_T").read_text())
    assert v.shape == (len(t), 3)
    np.testing.assert_allclose(loc[:, :2], [[0.01, 0.03], [0.02, 0.02], [0.03, 0.01]])


def test_parse_wall_heat_flux():
    t, q = parse_wall_heat_flux((FIXTURES / "wallHeatFlux.dat").read_text(), "hot")
    assert len(t) == len(q) > 10
    assert q[0] > 0  # heat enters through the hot wall
    with pytest.raises(ValueError):
        parse_wall_heat_flux((FIXTURES / "wallHeatFlux.dat").read_text(), "nonexistent")


def test_restart_duplicates_are_removed():
    text = "# Time\tvolAverage(T)\n0 1\n1 2\n1 3\n2 4\n"
    t, cols = parse_vol_field_value(text)
    np.testing.assert_array_equal(t, [0, 1, 2])
    np.testing.assert_array_equal(cols["volAverage(T)"], [1, 3, 4])


def test_crossing_time_rising_and_falling():
    t = np.array([0.0, 10.0, 20.0, 30.0])
    assert crossing_time(t, np.array([0.0, 0.5, 0.95, 1.0]), 0.9, True) == pytest.approx(
        10 + 10 * 0.4 / 0.45
    )
    assert crossing_time(t, np.array([1.0, 0.6, 0.05, 0.0]), 0.1, False) == pytest.approx(
        10 + 10 * 0.5 / 0.55
    )


def test_crossing_time_never_reached():
    t = np.linspace(0, 1, 5)
    assert math.isnan(crossing_time(t, np.linspace(0, 0.8, 5), 0.9, True))
    assert math.isnan(crossing_time(t, np.linspace(1, 0.2, 5), 0.1, False))


def test_crossing_at_first_sample():
    assert crossing_time(np.array([0.0, 1.0]), np.array([1.0, 1.0]), 0.9, True) == 0.0


def test_resample_refuses_extrapolation():
    t = np.array([0.0, 1.0, 2.0])
    with pytest.raises(ValueError):
        resample(t, t, np.array([0.0, 3.0]))
    np.testing.assert_allclose(resample(t, 2 * t, np.array([0.5, 1.5])), [1.0, 3.0])


def test_sample_times():
    np.testing.assert_allclose(sample_times(100.0, 4), [25, 50, 75, 100])


def test_energy_balance_closes_on_fixture():
    tv, cols = parse_vol_field_value((FIXTURES / "volFieldValue.dat").read_text())
    tw, q = parse_wall_heat_flux((FIXTURES / "wallHeatFlux.dat").read_text(), "hot")
    n = min(len(tv), len(tw))
    eb = energy_balance(
        tw[:n],
        q[:n],
        tv[:n],
        cols["volAverage(T)"][:n],
        cols["volAverage(phaseChange:alpha1)"][:n],
        0.04 * 0.04 * 0.001,
        920.0,
        2890.0,
        180000.0,
    )
    assert abs(eb.rel_error) < 1e-3


def test_parse_scalar_field():
    text = "FoamFile{}\ninternalField   nonuniform List<scalar> \n3\n(\n0\n0.5\n1\n)\n;\n"
    np.testing.assert_array_equal(parse_scalar_field(text), [0, 0.5, 1])
    assert parse_scalar_field("internalField   uniform 0.25;")[0] == 0.25
