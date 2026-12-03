"""Audited BCIC-IV-2a cache reader used by the standalone release."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


CHANNELS = 22
CACHED_SAMPLES = 1001
MODEL_SAMPLES = 1000


class BCIC2aCache:
    """Read the immutable A01T..A09E NPZ export."""

    def __init__(self, root: str | Path, *, require_audit: bool = True) -> None:
        self.root = Path(root)
        if require_audit:
            self.require_export_audit()

    def require_export_audit(self) -> dict:
        path = self.root / "export_audit.json"
        if not path.exists():
            raise FileNotFoundError(f"missing cache audit: {path}")
        audit = json.loads(path.read_text(encoding="utf-8"))
        if audit.get("status") != "PASS":
            raise RuntimeError(f"cache audit failed: {audit}")
        if audit.get("shape") != [288, CHANNELS, CACHED_SAMPLES]:
            raise RuntimeError(f"unexpected cache geometry: {audit.get('shape')}")
        return audit

    def load_session(self, subject: int, session: str):
        if subject not in range(1, 10) or session not in ("T", "E"):
            raise ValueError((subject, session))
        path = self.root / f"A{subject:02d}{session}.npz"
        with np.load(path, allow_pickle=False) as saved:
            x = saved["x"]
            y = saved["y"]
        if y.ndim != 1 or not np.issubdtype(y.dtype, np.integer):
            raise ValueError(f"{path}: expected integer vector labels")
        y = y.astype(np.int64, copy=False)
        if x.shape != (288, CHANNELS, CACHED_SAMPLES) or y.shape != (288,):
            raise ValueError(f"{path}: x={x.shape}, y={y.shape}")
        if x.dtype != np.float64 or not np.isfinite(x).all():
            raise ValueError(f"{path}: cache must be finite float64")
        if not np.isin(y, (0, 1, 2, 3)).all():
            raise ValueError(f"{path}: invalid labels")
        return x, y

    def load_subject(self, subject: int):
        parts = [self.load_session(subject, session) for session in ("T", "E")]
        x = np.concatenate([part[0][..., :MODEL_SAMPLES] for part in parts])
        y = np.concatenate([part[1] for part in parts])
        return x, y


__all__ = ["BCIC2aCache"]
