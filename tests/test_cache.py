"""Cache hashes are stable and sensitive to the inputs that matter."""

import numpy as np

from pcmcal.cache import ResultCache, canonical_theta, hash_payload
from pcmcal.experiments.common import Paths, make_simulator
from pcmcal.simulators.analytic import AnalyticSimulator
from pcmcal.simulators.openfoam import CaseVariant

from .conftest import REPO


def test_hash_payload_is_stable():
    # A fixed payload must always map to the same digest (guards against
    # accidental changes to the canonical serialisation).
    assert hash_payload({"b": [1, 2.5], "a": "x"}) == hash_payload({"a": "x", "b": [1, 2.5]})
    assert hash_payload({"a": 1}) == "015abd7f5cc57a2d"


def test_canonical_theta_absorbs_float_noise():
    assert canonical_theta([5.5, 1.0]) == canonical_theta([5.5 + 1e-12, 1.0 - 1e-12])


def test_openfoam_key_stable_and_sensitive(cfg, tmp_path):
    paths = Paths(tmp_path)
    a = make_simulator(cfg, paths, template_root=REPO)
    b = make_simulator(cfg, paths, template_root=REPO)
    k = a.cache_key((5.5, 1.0), "melting")
    assert k == b.cache_key(np.array([5.5, 1.0]), "melting")
    assert k != a.cache_key((5.5, 1.1), "melting")
    assert k != a.cache_key((5.5, 1.0), "solidification")
    fine = make_simulator(cfg, paths, variant=CaseVariant(mesh="fine"), template_root=REPO)
    assert k != fine.cache_key((5.5, 1.0), "melting")


def test_result_cache_roundtrip(cfg, tmp_path):
    r = AnalyticSimulator(cfg).run((6.0, 2.0), "melting")
    c = ResultCache(tmp_path)
    c.put(r)
    back = c.get(r.key)
    assert back is not None
    np.testing.assert_allclose(back.fl, r.fl)
    assert back.t90 == r.t90
    assert c.get("0" * 16) is None
