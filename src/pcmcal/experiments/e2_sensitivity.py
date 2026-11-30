"""E2: Sobol sensitivity indices on the emulators, for t90 and time-averaged f_l."""

from __future__ import annotations

from typing import Any

import numpy as np

from pcmcal.config import Config
from pcmcal.experiments.common import Paths, write_json
from pcmcal.experiments.e1_emulator import MODES, load_emulator
from pcmcal.sensitivity import sobol_indices


def run(cfg: Config, paths: Paths, backend: str) -> dict[str, Any]:
    s = cfg.sensitivity
    out: dict[str, Any] = {"names": cfg.param_names, "n_base": s.n_base}
    for mode in MODES:
        emu = load_emulator(cfg, paths, backend, mode)

        def f_t90(X: np.ndarray, emu=emu) -> np.ndarray:
            return emu.predict_t90(X)[0]

        def f_flbar(X: np.ndarray, emu=emu) -> np.ndarray:
            return emu.split(emu.predict_series(X)[0])["fl"].mean(axis=1)

        out[mode] = {
            "t90": sobol_indices(
                f_t90, cfg.param_names, cfg.bounds, s.n_base, s.seed, s.n_bootstrap
            ),
            "fl_time_avg": sobol_indices(
                f_flbar, cfg.param_names, cfg.bounds, s.n_base, s.seed, s.n_bootstrap
            ),
        }
    write_json(paths.exp("e2") / f"e2_{backend}.json", out)
    return out
