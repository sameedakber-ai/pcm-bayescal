"""Calibration recovers known parameters on the analytic backend."""

import numpy as np

from pcmcal.calibration import calibrate, contains, noise_sigma, synthetic_observations
from pcmcal.design import training_design
from pcmcal.emulator import SERIES, fit_emulator
from pcmcal.postprocess import sample_times
from pcmcal.simulators.analytic import AnalyticSimulator


def test_recovers_known_parameters(fast_cfg):
    cfg = fast_cfg
    sim = AnalyticSimulator(cfg)
    mode = "melting"
    grid = sample_times(cfg.mode(mode).end_time, cfg.emulator.n_times)
    X = training_design(cfg)
    res = [sim.run(x, mode) for x in X]
    Y = np.array([np.concatenate([r.signals(grid)[s] for s in SERIES]) for r in res])
    emu = fit_emulator(mode, grid, X, Y, np.array([r.t90 for r in res]), cfg.bounds, cfg.emulator)
    truth = np.array(cfg.calibration.theta_true_melting)
    clean = np.concatenate([sim.run(truth, mode).signals(grid)[s] for s in SERIES])
    sigma = noise_sigma(cfg.calibration, cfg.emulator.n_times)
    y = synthetic_observations(clean, sigma, seed=1)
    oc = calibrate(emu, y, sigma, cfg.bounds, cfg.calibration)
    assert oc.mcmc.converged
    assert all(contains(oc.mcmc_summary, truth))
    assert oc.agreement_pass
