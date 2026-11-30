"""The GP emulators recover known smooth functions."""

import numpy as np

from pcmcal.design import holdout_design, training_design
from pcmcal.emulator import ScalarEmulator, SeriesEmulator, r2_score, series_scores


def _branin_like(X: np.ndarray) -> np.ndarray:
    u = (X[:, 0] - 4.0) / 4.0
    v = (X[:, 1] - 0.5) / 7.5
    return np.sin(3 * u) + (v - 0.4) ** 2 * 2 + u * v


def test_scalar_emulator_recovers_function(fast_cfg):
    cfg = fast_cfg
    X, Xh = training_design(cfg), holdout_design(cfg)
    emu = ScalarEmulator(cfg.bounds, cfg.emulator).fit(X, _branin_like(X))
    mu, var = emu.predict(Xh)
    assert r2_score(_branin_like(Xh), mu) > 0.99
    assert np.all(var > 0)


def test_series_emulator_recovers_function(fast_cfg):
    cfg = fast_cfg
    X, Xh = training_design(cfg), holdout_design(cfg)
    t = np.linspace(0.04, 1, 25)

    def f(X):
        a = 1 + 0.3 * (X[:, :1] - 6) / 2
        b = 1 + 0.2 * (X[:, 1:2] - 4.25) / 3.75
        s = [
            1 - np.exp(-((t / (0.4 * a * b)) ** 2)),
            50 + 20 * np.tanh(t / a),
            40 + 5 * t * b,
            30 + 10 * np.sin(2 * t * a),
        ]
        return np.hstack(s)

    emu = SeriesEmulator(cfg.bounds, cfg.emulator).fit(X, f(X))
    mu, var = emu.predict(Xh)
    Y = f(Xh)
    for i in range(4):
        sc = series_scores(Y[:, i * 25 : (i + 1) * 25], mu[:, i * 25 : (i + 1) * 25], 1e-6)
        assert sc["r2_pooled"] > 0.99
    assert var.shape == mu.shape and np.all(var > 0)
    assert emu.explained.sum() >= cfg.emulator.pca_variance


def test_degenerate_times_are_skipped():
    y = np.ones((5, 3))
    y[:, 2] = np.arange(5)
    sc = series_scores(y, y + 0.0, degenerate_std=1e-3)
    assert sc["n_times_scored"] == 1 and sc["r2_time_avg"] == 1.0


def test_fast_predict_matches_sklearn(fast_cfg):
    from pcmcal.design import scale_to_unit
    from pcmcal.emulator import gp_predict

    X = training_design(fast_cfg)
    emu = ScalarEmulator(fast_cfg.bounds, fast_cfg.emulator).fit(X, _branin_like(X))
    U = scale_to_unit(holdout_design(fast_cfg), fast_cfg.bounds)
    mu, sd = emu.gp.predict(U, return_std=True)
    m2, v2 = gp_predict(emu.gp, U)
    np.testing.assert_allclose(m2, mu, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.sqrt(v2), sd, rtol=1e-6, atol=1e-9)
