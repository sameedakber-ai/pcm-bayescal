import math

import numpy as np
import pytest

from pcmcal.verification import (
    choose_mesh,
    mesh_study,
    neumann_front,
    neumann_lambda,
    neumann_temperature,
)


def test_one_phase_limit():
    # Ste_s = 0: lambda exp(lambda^2) erf(lambda) = Ste / sqrt(pi)
    ste = 0.4
    lam = neumann_lambda(ste, 0.0)
    assert lam * math.exp(lam**2) * math.erf(lam) == pytest.approx(ste / math.sqrt(math.pi))


def test_neumann_profile_is_continuous_at_front():
    lam = neumann_lambda(0.4, 0.5)
    alpha, t = 6.77e-8, 3600.0
    s = neumann_front(np.array([t]), lam, alpha)[0]
    T = neumann_temperature(np.array([s * (1 - 1e-9), s * (1 + 1e-9)]), t, lam, alpha, 80, 55, 23)
    np.testing.assert_allclose(T, [55, 55], atol=1e-5)


def test_mesh_study_second_order():
    exact, r = 100.0, 1.5
    vals = tuple(exact + 10 * h**2 for h in (1.0, 1 / r, 1 / r**2))
    st = mesh_study(vals, r)
    assert st.observed_order == pytest.approx(2.0)
    assert st.extrapolated == pytest.approx(exact)
    assert choose_mesh(st.rel_diff, 0.03) == 1


def test_mesh_study_non_monotone():
    st = mesh_study((100.0, 101.0, 100.5), 1.5)
    assert math.isnan(st.observed_order)
