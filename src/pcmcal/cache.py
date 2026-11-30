"""Content-addressed cache of parsed simulation results.

The key is a SHA-256 hash of a canonical JSON payload that contains every input
that can change a result: the relevant configuration subset, the parameter
vector (rounded), the mode, the backend version and the case-template content.
Parsed results are small JSON files under ``data/processed/cache/`` so that a
fresh clone can regenerate every figure without rerunning CFD.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from pcmcal.simulators.base import SimResult

THETA_DECIMALS = 8  # rounding applied to theta before hashing


def canonical_theta(theta: np.ndarray | tuple[float, ...] | list[float]) -> list[float]:
    """Round a parameter vector so that tiny floating-point noise maps to one key."""
    return [round(float(v), THETA_DECIMALS) for v in theta]


def hash_payload(payload: dict[str, Any]) -> str:
    """Stable 16-hex-character SHA-256 digest of a JSON-serialisable mapping."""
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=_default)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"not JSON serialisable: {type(obj).__name__}")


def hash_files(paths: list[Path]) -> str:
    """Digest of the names and contents of a list of files (order independent)."""
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


class ResultCache:
    """Directory of ``<key>.json`` parsed results."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def path(self, key: str) -> Path:
        return self.root / f"{key}.json"

    def get(self, key: str) -> SimResult | None:
        p = self.path(key)
        if not p.exists():
            return None
        with p.open() as fh:
            return SimResult.from_json(json.load(fh))

    def put(self, result: SimResult) -> Path:
        if not result.key:
            raise ValueError("result has no cache key")
        self.root.mkdir(parents=True, exist_ok=True)
        p = self.path(result.key)
        tmp = p.with_suffix(".tmp")
        with tmp.open("w") as fh:
            json.dump(result.to_json(), fh, default=_default)
        tmp.replace(p)
        return p
