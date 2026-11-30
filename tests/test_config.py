import dataclasses

import pytest
import yaml

from pcmcal.config import load_config, to_dict, validate

from .conftest import REPO


def test_default_config_loads(cfg):
    assert cfg.param_names[:2] == ["log10Cu", "dTm"]
    assert cfg.pcm.prandtl == pytest.approx(0.00506 * 2890 / 0.18)
    assert set(cfg.modes) == {"melting", "solidification"}


def test_unknown_key_rejected(tmp_path):
    raw = yaml.safe_load((REPO / "configs" / "default.yaml").read_text())
    raw["pcm"]["typo_key"] = 1.0
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(KeyError, match="typo_key"):
        load_config(p)


def test_validation_catches_truth_outside_prior(cfg):
    cal = dataclasses.replace(cfg.calibration, theta_true_melting=[9.0, 1.0])
    with pytest.raises(ValueError, match="outside the prior"):
        validate(dataclasses.replace(cfg, calibration=cal))


def test_roundtrip_to_dict(cfg):
    d = to_dict(cfg)
    assert d["cavity"]["probes"]["P2"] == [0.5, 0.5]
    assert "source" not in d
