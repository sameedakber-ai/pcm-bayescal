"""Analytic references and mesh-convergence measures used in E0 (pure functions)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import erf, erfc


def neumann_lambda(ste_liquid: float, ste_solid: float, diffusivity_ratio: float = 1.0) -> float:
    """Root lambda of the two-phase Neumann (Stefan) melting problem.

    A semi-infinite solid at T_i < T_m is melted from x = 0 held at T_h > T_m.
    The front is s(t) = 2 lambda sqrt(alpha_l t), with lambda solving

        Ste_l exp(-lambda^2) / erf(lambda)
          - Ste_s nu exp(-nu^2 lambda^2) / erfc(nu lambda) = sqrt(pi) lambda,

    where Ste_l = cp_l (T_h - T_m)/L, Ste_s = cp_s (T_m - T_i)/L and
    nu = sqrt(alpha_l / alpha_s) (``diffusivity_ratio`` = nu^2). With equal
    properties in both phases (nu = 1) this reduces to the textbook form.
    """
    nu = math.sqrt(diffusivity_ratio)

    def f(lam: float) -> float:
        return (
            ste_liquid * math.exp(-(lam**2)) / math.erf(lam)
            - ste_solid * nu * math.exp(-(nu**2) * lam**2) / math.erfc(nu * lam)
            - math.sqrt(math.pi) * lam
        )

    return float(brentq(f, 1e-8, 5.0, xtol=1e-14))


def neumann_front(t: np.ndarray, lam: float, diffusivity: float) -> np.ndarray:
    """Front position s(t) = 2 lambda sqrt(alpha t) in m, for times t (s)."""
    return 2.0 * lam * np.sqrt(diffusivity * np.asarray(t, dtype=float))


def neumann_temperature(
    x: np.ndarray, t: float, lam: float, diffusivity: float, T_h: float, T_m: float, T_i: float
) -> np.ndarray:
    """Temperature profile T(x, t) of the two-phase Neumann solution (equal properties)."""
    eta = np.asarray(x, dtype=float) / (2.0 * math.sqrt(diffusivity * t))
    liquid = T_h - (T_h - T_m) * erf(eta) / math.erf(lam)
    solid = T_i + (T_m - T_i) * erfc(eta) / math.erfc(lam)
    return np.where(eta < lam, liquid, solid)


@dataclass(frozen=True)
class MeshStudy:
    """Three-mesh convergence summary for one scalar (coarse, medium, fine order).

    Attributes:
        values: (3,) scalar on coarse, medium, fine meshes.
        ratio: grid refinement ratio r (cells per side, fine/medium).
        rel_diff: (2,) |f_coarse - f_medium| / |f_medium| and |f_medium - f_fine| / |f_fine|.
        observed_order: p = ln(|e_cm / e_mf|) / ln(r), NaN if not monotone.
        extrapolated: Richardson estimate f_fine + (f_fine - f_medium) / (r^p - 1).
        gci_fine: grid convergence index of the fine mesh (safety factor 1.25).
    """

    values: tuple[float, float, float]
    ratio: float
    rel_diff: tuple[float, float]
    observed_order: float
    extrapolated: float
    gci_fine: float


GCI_SAFETY = 1.25  # Roache's safety factor for three-grid studies


def mesh_study(values: tuple[float, float, float], ratio: float) -> MeshStudy:
    """Richardson-style summary of a scalar computed on three meshes."""
    f1, f2, f3 = values
    e12, e23 = f2 - f1, f3 - f2
    rel = (abs(e12) / abs(f2), abs(e23) / abs(f3))
    if e12 == 0 or e23 == 0 or np.sign(e12) != np.sign(e23):
        p = math.nan
        extrap = math.nan
        gci = math.nan
    else:
        p = math.log(abs(e12 / e23)) / math.log(ratio)
        extrap = f3 + e23 / (ratio**p - 1.0)
        gci = GCI_SAFETY * abs(e23 / f3) / (ratio**p - 1.0)
    return MeshStudy(
        values=(f1, f2, f3),
        ratio=ratio,
        rel_diff=rel,
        observed_order=p,
        extrapolated=extrap,
        gci_fine=gci,
    )


def choose_mesh(rel_diffs: tuple[float, float], tolerance: float) -> int | None:
    """Index (0 coarse, 1 medium) of the coarsest mesh whose change to the next finer
    mesh is below ``tolerance``; None if neither satisfies it."""
    for i, d in enumerate(rel_diffs):
        if d < tolerance:
            return i
    return None
