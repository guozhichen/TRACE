"""Physically separate OpenBMI Session-2 targets using the original converter."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..openbmi.data import parse_subject
from ..openbmi.protocol import SUBJECTS, PROTOCOL_ID as LOSO_PROTOCOL_ID
from ..target import _openbmi_subject
from .protocol import PROTOCOL_ID, TARGET_SESSION


def prepare(
    dataset_root: Path | None, output_root: Path, subjects=SUBJECTS,
    *, subject_cache_root: Path | None = None,
) -> dict:
    """Convert official BIDS or mask an existing locked whole-subject cache.

    This is the existing physical session split, restricted to inference
    targets. It has no numerical preprocessing beyond the original converter.
    Whole-cache masks and deployed aligned files were compared on 06 for all
    54 subjects and both sessions: signals/labels/dtypes equal, max abs 0.
    """
    if (dataset_root is None) == (subject_cache_root is None):
        raise ValueError("provide exactly one of dataset_root or subject_cache_root")
    output_root = Path(output_root)
    subjects = tuple(subjects)
    if not subjects or any(subject not in SUBJECTS for subject in subjects):
        raise ValueError("OpenBMI subjects must be in 1..54")
    output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for subject in subjects:
        if subject_cache_root is not None:
            x, y, sessions = _openbmi_subject(Path(subject_cache_root), subject)
        else:
            x, y, sessions, _ = parse_subject(Path(dataset_root), subject)
        mask = sessions == TARGET_SESSION
        x, y = np.ascontiguousarray(x[mask]), np.ascontiguousarray(y[mask])
        destination = output_root / f"subject{subject:02d}_session{TARGET_SESSION}.npz"
        temporary = destination.with_suffix(".tmp.npz")
        np.savez(temporary, x=x, y=y)
        temporary.replace(destination)
        rows.append({"subject": subject, "session": TARGET_SESSION, "trials": len(y)})
    manifest = {
        "status": "complete" if set(subjects) == set(SUBJECTS) else "partial",
        "protocol_id": PROTOCOL_ID, "target_session": TARGET_SESSION,
        "derived_from_protocol": LOSO_PROTOCOL_ID,
        "expected_files": len(rows), "rows": rows,
        "preparation": "original BIDS whole-subject arrays, physical session-2 mask",
    }
    temporary_manifest = output_root / "manifest.json.tmp"
    temporary_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary_manifest.replace(output_root / "manifest.json")
    return manifest
