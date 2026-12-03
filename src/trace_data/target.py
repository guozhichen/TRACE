"""Load target recordings only; the inference runtime owns normalization."""

from __future__ import annotations

import json
from numbers import Integral
from pathlib import Path

import numpy as np

from .bcic2a.data import BCIC2aCache
from .bcic2b.data import BCIC2bCache, TEST_SESSIONS
from .openbmi.protocol import (
    CHANNELS, NUM_CHANNELS, PROTOCOL_ID as OPENBMI_LOSO_ID,
    SUBJECTS as OPENBMI_SUBJECTS, TRIALS_PER_SESSION, WINDOW_SAMPLES,
)
from .openbmi_cross_session.protocol import TARGET_SESSION


def _protocol(value: str) -> str:
    normalized = value.casefold().replace("-", "_")
    if normalized == "loso":
        return "loso"
    if normalized in ("cross_session", "cs", "tte"):
        return "cross_session"
    raise ValueError("protocol must be 'loso' or 'cross_session' (aliases: cs, tte)")


def _labels(y: np.ndarray, classes: int, path: Path) -> np.ndarray:
    if y.ndim != 1 or not np.issubdtype(y.dtype, np.integer):
        raise ValueError(f"{path}: expected one-dimensional integer labels")
    if not np.isin(y, range(classes)).all():
        raise ValueError(f"{path}: expected zero-based labels in [0, {classes})")
    return np.ascontiguousarray(y, dtype=np.int64)


def _openbmi_arrays(path: Path, trials: int):
    with np.load(path, allow_pickle=False) as saved:
        x = saved["x"]
        y = _labels(saved["y"], 2, path)
    if x.shape != (trials, 1, NUM_CHANNELS, WINDOW_SAMPLES) or y.shape != (trials,):
        raise ValueError(f"{path}: x={x.shape}, y={y.shape}")
    if x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError(f"{path}: expected finite float32 OpenBMI cache")
    return x, y


def _openbmi_subject(cache_root: Path, subject: int):
    manifest_path = cache_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("protocol") != OPENBMI_LOSO_ID
            or manifest.get("channels") != list(CHANNELS)):
        raise ValueError("OpenBMI subject cache does not match the locked BIDS export")
    path = cache_root / f"subject{subject:02d}.npz"
    x, y = _openbmi_arrays(path, 2 * TRIALS_PER_SESSION)
    with np.load(path, allow_pickle=False) as saved:
        sessions = saved["session"]
    if (sessions.shape != y.shape or not np.issubdtype(sessions.dtype, np.integer)
            or not np.isin(sessions, (1, 2)).all()):
        raise ValueError(f"{path}: invalid session vector")
    for session in (1, 2):
        session_y = y[sessions == session]
        if (len(session_y) != TRIALS_PER_SESSION
                or not np.array_equal(np.bincount(session_y, minlength=2), [50, 50])):
            raise ValueError(f"{path}: invalid session {session} trial count/labels")
    return x, y, sessions


def _openbmi_aligned(cache_root: Path, subject: int):
    # Match the deployed cross-session reader's physical filename. Do not
    # infer aligned provenance from a LOSO manifest or a legacy protocol ID.
    path = cache_root / f"subject{subject:02d}_session{TARGET_SESSION}.npz"
    x, y = _openbmi_arrays(path, TRIALS_PER_SESSION)
    if not np.array_equal(np.bincount(y, minlength=2), [50, 50]):
        raise ValueError(f"{path}: expected 50 trials of each class")
    return x, y


def verify_openbmi_target(
    subject: int, subject_cache_root: str | Path, aligned_cache_root: str | Path,
) -> dict:
    """Compare actual session-2 x/y/dtype/order against an aligned reference.

    This is a per-subject, per-cache comparison; it establishes no equivalence
    for other subjects or future cache files. No provenance marker is persisted.
    """
    if isinstance(subject, bool) or not isinstance(subject, Integral) or subject not in OPENBMI_SUBJECTS:
        raise ValueError(f"OpenBMI subject must be an integer in 1..54: {subject!r}")
    x, y, sessions = _openbmi_subject(Path(subject_cache_root), subject)
    reference_x, reference_y = _openbmi_aligned(Path(aligned_cache_root), subject)
    masked_x, masked_y = x[sessions == TARGET_SESSION], y[sessions == TARGET_SESSION]
    if (masked_x.dtype != reference_x.dtype
            or not np.array_equal(masked_x, reference_x)
            or not np.array_equal(masked_y, reference_y)):
        raise ValueError(f"subject {subject}: whole-cache session 2 differs from aligned target")
    return {"subject": int(subject), "trials": len(reference_y),
            "signals_equal": True, "labels_equal": True, "dtype_equal": True}


def load_target(
    dataset: str, protocol: str, subject: int, cache_root: str | Path,
    *, openbmi_layout: str = "aligned",
) -> tuple[np.ndarray, np.ndarray]:
    """Return raw target x and zero-based int64 y, without scaling or fitting.

    2a LOSO: T then E, (576,22,1000), float64.
    2a cross-session: E, (288,22,1001), float64; runtime scales then crops.
    2b either protocol: 04E then 05E, (N,1,3,1000), source float32.
    OpenBMI LOSO: locked whole-subject cache, (200,1,20,1000), float32.
    OpenBMI cross-session: aligned session 2, (100,1,20,1000), float32.

    Optional OpenBMI cross-session ``openbmi_layout='subject'`` reads session
    2 from the locked whole cache. This is equivalent to the physical split;
    no automatic fallback or private reference is needed.
    """
    dataset = dataset.casefold().replace("-", "_")
    dataset = {"2a": "bcic2a", "2b": "bcic2b"}.get(dataset, dataset)
    protocol = _protocol(protocol)
    if dataset not in ("bcic2a", "bcic2b", "openbmi"):
        raise ValueError("dataset must be 'bcic2a', 'bcic2b', or 'openbmi'")
    limit = 54 if dataset == "openbmi" else 9
    if isinstance(subject, bool) or not isinstance(subject, Integral) or subject not in range(1, limit + 1):
        raise ValueError(f"subject must be an integer in 1..{limit}: {subject!r}")
    root = Path(cache_root)
    if dataset != "openbmi" or protocol == "loso":
        if openbmi_layout != "aligned":
            raise ValueError("OpenBMI layout options apply only to OpenBMI cross_session")
    if dataset == "bcic2a":
        cache = BCIC2aCache(root)
        return (cache.load_subject(subject) if protocol == "loso"
                else cache.load_session(subject, "E"))
    if dataset == "bcic2b":
        cache = BCIC2bCache(root)
        pairs = [cache.load(subject, session) for session in TEST_SESSIONS]
        for x, y in pairs:
            if x.dtype != np.float32 or not np.isfinite(x).all() or len(y) == 0:
                raise ValueError("expected finite, nonempty float32 BCIC2b target cache")
        return np.concatenate([x for x, _ in pairs]), np.concatenate([y for _, y in pairs])
    if protocol == "loso":
        x, y, _ = _openbmi_subject(root, subject)
        return x, y
    if openbmi_layout == "aligned":
        return _openbmi_aligned(root, subject)
    if openbmi_layout != "subject":
        raise ValueError("openbmi_layout must be 'aligned' or 'subject'")
    x, y, sessions = _openbmi_subject(root, subject)
    mask = sessions == TARGET_SESSION
    return x[mask], y[mask]
