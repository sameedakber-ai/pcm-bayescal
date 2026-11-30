"""Typed configuration loaded from YAML.

Every number used by the pipeline is defined in ``configs/default.yaml`` and
reaches the code through the dataclasses below. Unknown or missing keys raise
an error so that a typo in the YAML cannot silently fall back to a default.
"""

from __future__ import annotations

import dataclasses
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

KELVIN_OFFSET = 273.15  # physical constant, K


@dataclass(frozen=True)
class OpenFOAMConfig:
    bashrc: str
    expected_version: str
    solver_module: str
    n_workers: int
    max_retries: int
    min_success_fraction: float
    timeout_s: float
    stale_after_s: float
    poll_s: float


@dataclass(frozen=True)
class PCMConfig:
    T_melt_C: float
    latent_heat: float
    conductivity: float
    density: float
    cp: float
    viscosity: float
    beta: float
    mol_weight: float

    @property
    def prandtl(self) -> float:
        """Prandtl number mu*cp/k (dimensionless)."""
        return self.viscosity * self.cp / self.conductivity

    @property
    def diffusivity(self) -> float:
        """Thermal diffusivity k/(rho*cp) in m^2/s."""
        return self.conductivity / (self.density * self.cp)


@dataclass(frozen=True)
class PhaseChangeConfig:
    q: float
    relax: float
    alpha1e: float


@dataclass(frozen=True)
class CavityConfig:
    width: float
    height: float
    depth: float
    meshes: dict[str, int]
    production_mesh: str
    probes: dict[str, list[float]]
    max_courant: float
    max_delta_t: float
    initial_delta_t: float
    write_precision: int
    p_ref: float
    snapshot_fractions: list[float]


@dataclass(frozen=True)
class ModeConfig:
    T_init_C: float
    T_wall_C: float
    liquid_init: float
    end_time: float
    threshold: float
    rising: bool


@dataclass(frozen=True)
class ParameterConfig:
    name: str
    label: str
    low: float
    high: float

    @property
    def width(self) -> float:
        return self.high - self.low


@dataclass(frozen=True)
class StefanConfig:
    length: float
    n_cells: int
    thickness: float
    dTm: float
    log10Cu: float
    T_init_C: float
    T_wall_C: float
    end_time: float
    check_times: list[float]
    max_delta_t: float
    dt_study: list[float]
    tolerance: float


@dataclass(frozen=True)
class VerificationConfig:
    theta_mid: list[float]
    mesh_tolerance: float
    energy_tolerance: float
    end_time_coverage: float
    mesh_end_time: float
    probe_end_time: dict[str, float]
    end_time_margin: float
    end_time_round: float


@dataclass(frozen=True)
class DesignConfig:
    n_train: int
    seed_train: int
    n_holdout: int
    seed_holdout: int
    scramble: bool


@dataclass(frozen=True)
class SnapshotConfig:
    log10Cu: list[float]
    dTm: float


@dataclass(frozen=True)
class GateConfig:
    r2_min: float
    nrmse_max: float


@dataclass(frozen=True)
class AdaptiveConfig:
    n_add: int
    max_rounds: int
    n_candidates: int
    seed: int
    min_separation: float


@dataclass(frozen=True)
class EmulatorConfig:
    n_times: int
    n_dense: int
    pca_variance: float
    n_restarts: int
    seed: int
    length_scale_bounds: list[float]
    noise_level_bounds: list[float]
    constant_bounds: list[float]
    degenerate_std: dict[str, float]
    gate: GateConfig
    adaptive: AdaptiveConfig
    timing_n_eval: int
    timing_n_single: int


@dataclass(frozen=True)
class SensitivityConfig:
    n_base: int
    seed: int
    n_bootstrap: int


@dataclass(frozen=True)
class MCMCConfig:
    n_walkers: int
    seed: int
    chunk: int
    max_steps: int
    tau_factor: float
    init_scale: float
    thin_for_arviz: int


@dataclass(frozen=True)
class GridConfig:
    n: int


@dataclass(frozen=True)
class CalibrationConfig:
    theta_true_melting: list[float]
    theta_true_solidification: list[float]
    sigma_T: float
    sigma_fl: float
    noise_seed: dict[str, int]
    credible_mass: float
    mcmc: MCMCConfig
    grid: GridConfig
    agreement_tolerance: float
    closing_rmse_factor: float
    n_predictive: int
    ppc_slack: float
    ppc_noise_replicates: int
    ppc_replicate_seed: int


@dataclass(frozen=True)
class PlottingConfig:
    dpi: int
    hpd_masses: list[float]


@dataclass(frozen=True)
class Config:
    openfoam: OpenFOAMConfig
    pcm: PCMConfig
    phase_change: PhaseChangeConfig
    gravity: float
    cavity: CavityConfig
    modes: dict[str, ModeConfig]
    parameters: list[ParameterConfig]
    stefan: StefanConfig
    verification: VerificationConfig
    design: DesignConfig
    snapshots: SnapshotConfig
    emulator: EmulatorConfig
    sensitivity: SensitivityConfig
    calibration: CalibrationConfig
    plotting: PlottingConfig
    source: str = field(default="", compare=False)

    @property
    def param_names(self) -> list[str]:
        return [p.name for p in self.parameters]

    @property
    def bounds(self) -> list[tuple[float, float]]:
        """Prior / design box as [(low, high), ...] in parameter order."""
        return [(p.low, p.high) for p in self.parameters]

    def mode(self, name: str) -> ModeConfig:
        if name not in self.modes:
            raise KeyError(f"unknown mode {name!r}; expected one of {sorted(self.modes)}")
        return self.modes[name]


def _build(tp: Any, value: Any, path: str) -> Any:
    """Recursively convert plain YAML data into the annotated type ``tp``."""
    origin = typing.get_origin(tp)
    if dataclasses.is_dataclass(tp):
        if not isinstance(value, dict):
            raise TypeError(f"{path}: expected a mapping, got {type(value).__name__}")
        hints = typing.get_type_hints(tp)
        fields_ = {f.name: f for f in dataclasses.fields(tp) if f.init and f.name != "source"}
        unknown = set(value) - set(fields_)
        if unknown:
            raise KeyError(f"{path}: unknown keys {sorted(unknown)}")
        missing = [n for n in fields_ if n not in value]
        if missing:
            raise KeyError(f"{path}: missing keys {missing}")
        return tp(**{n: _build(hints[n], value[n], f"{path}.{n}") for n in fields_})
    if origin is list:
        (item_tp,) = typing.get_args(tp)
        if not isinstance(value, list):
            raise TypeError(f"{path}: expected a list")
        return [_build(item_tp, v, f"{path}[{i}]") for i, v in enumerate(value)]
    if origin is dict:
        _, val_tp = typing.get_args(tp)
        if not isinstance(value, dict):
            raise TypeError(f"{path}: expected a mapping")
        return {str(k): _build(val_tp, v, f"{path}.{k}") for k, v in value.items()}
    if origin in (typing.Union, types.UnionType):
        return value
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise TypeError(f"{path}: expected a number, got {value!r}")
        return float(value)
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{path}: expected an integer, got {value!r}")
        return value
    if tp is bool:
        if not isinstance(value, bool):
            raise TypeError(f"{path}: expected true/false, got {value!r}")
        return value
    if tp is str:
        return str(value)
    return value


def validate(cfg: Config) -> None:
    """Raise ValueError if the configuration is physically or logically inconsistent."""
    errors: list[str] = []
    if len(cfg.parameters) < 1:
        errors.append("at least one parameter is required")
    for p in cfg.parameters:
        if not p.high > p.low:
            errors.append(f"parameter {p.name}: high must exceed low")
    names = cfg.param_names
    if names[:2] != ["log10Cu", "dTm"]:
        errors.append("the first two parameters must be log10Cu and dTm")
    if cfg.cavity.production_mesh not in cfg.cavity.meshes:
        errors.append("cavity.production_mesh must be one of cavity.meshes")
    for name, m in cfg.modes.items():
        if not 0.0 <= m.liquid_init <= 1.0:
            errors.append(f"mode {name}: liquid_init must be in [0, 1]")
        if m.end_time <= 0:
            errors.append(f"mode {name}: end_time must be positive")
        hot = m.T_wall_C > cfg.pcm.T_melt_C
        if hot != m.rising:
            errors.append(f"mode {name}: rising must match whether the wall is above T_melt")
    for key in ("melting", "solidification"):
        if key not in cfg.modes:
            errors.append(f"mode {key} is required")
    if not 0 < cfg.emulator.pca_variance <= 1:
        errors.append("emulator.pca_variance must be in (0, 1]")
    if not 0 < cfg.calibration.credible_mass < 1:
        errors.append("calibration.credible_mass must be in (0, 1)")
    for theta in (cfg.calibration.theta_true_melting, cfg.calibration.theta_true_solidification):
        for v, p in zip(theta, cfg.parameters, strict=False):
            if not p.low <= v <= p.high:
                errors.append(f"true value {v} of {p.name} lies outside the prior")
    if sorted(cfg.stefan.check_times) != cfg.stefan.check_times:
        errors.append("stefan.check_times must be increasing")
    if cfg.stefan.check_times and cfg.stefan.check_times[-1] > cfg.stefan.end_time:
        errors.append("stefan.check_times must not exceed stefan.end_time")
    if errors:
        raise ValueError("invalid configuration:\n  " + "\n  ".join(errors))


def load_config(path: str | Path) -> Config:
    """Load, type-check and validate a YAML configuration file."""
    path = Path(path)
    with path.open() as fh:
        raw = yaml.safe_load(fh)
    cfg = _build(Config, raw, "config")
    cfg = dataclasses.replace(cfg, source=str(path))
    validate(cfg)
    return cfg


def to_dict(obj: Any) -> Any:
    """Convert a (nested) config dataclass back to plain Python data."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_dict(getattr(obj, f.name)) for f in dataclasses.fields(obj) if f.compare}
    if isinstance(obj, list | tuple):
        return [to_dict(v) for v in obj]
    if isinstance(obj, dict):
        return {k: to_dict(v) for k, v in obj.items()}
    return obj
