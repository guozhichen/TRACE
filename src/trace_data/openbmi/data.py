"""Exact NEMAR BIDS offline-MI session converter; no normalization."""
from __future__ import annotations
import csv
import json
from pathlib import Path
from typing import Iterable
import numpy as np
from .protocol import (
    CHANNELS, CLASSES, NUM_CHANNELS, PROTOCOL_ID, RAW_SFREQ, SESSIONS,
    SFREQ, SOURCE_PHASE, SUBJECTS, TRIALS_PER_SESSION, WINDOW_SAMPLES,
    relative_bids_path,
)

def _normalized_channel(name: str) -> str:
    value = name.strip().casefold().replace("eeg ", "")
    return value.removesuffix("-ref").removesuffix("-0")


def _read_events(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    rows = [row for row in rows if row.get("trial_type") in {"right_hand", "left_hand"}]
    if len(rows) != TRIALS_PER_SESSION:
        raise ValueError(f"{path}: expected {TRIALS_PER_SESSION} MI events, found {len(rows)}")
    return rows


def parse_session(path: Path, events_path: Path | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    import mne
    from scipy.signal import resample_poly

    if events_path is None:
        events_path = path.with_name(path.name.replace("_eeg.bdf", "_events.tsv"))
    # Some original BDF annotation bytes are not valid UTF-8. Labels and
    # onsets come from the versioned BIDS events.tsv, so latin1 is used only
    # to let MNE open the signal container losslessly.
    raw = mne.io.read_raw_bdf(
        path, preload=False, encoding="latin1", verbose="ERROR"
    )
    fs = int(round(raw.info["sfreq"]))
    if fs != RAW_SFREQ:
        raise ValueError(f"{path}: expected {RAW_SFREQ} Hz, found {fs}")
    lookup = {_normalized_channel(name): name for name in raw.ch_names}
    missing = [name for name in CHANNELS if _normalized_channel(name) not in lookup]
    if missing:
        raise ValueError(f"{path}: missing channels {missing}; available={raw.ch_names}")
    picks = [lookup[_normalized_channel(name)] for name in CHANNELS]
    events = _read_events(events_path)
    raw_samples = WINDOW_SAMPLES * RAW_SFREQ // SFREQ
    rows, labels = [], []
    for event in events:
        start = int(event["sample"])
        stop = start + raw_samples
        if start < 0 or stop > raw.n_times:
            raise ValueError(f"{path}: event window [{start},{stop}) outside {raw.n_times}")
        segment = raw.get_data(picks=picks, start=start, stop=stop)
        segment = resample_poly(segment, up=SFREQ, down=RAW_SFREQ, axis=-1)
        if segment.shape != (NUM_CHANNELS, WINDOW_SAMPLES):
            raise RuntimeError(f"{path}: resample produced {segment.shape}")
        rows.append(segment)
        labels.append(0 if event["trial_type"] == "right_hand" else 1)
    x = np.ascontiguousarray(np.stack(rows)[:, None], dtype=np.float32)
    y = np.ascontiguousarray(labels, dtype=np.int64)
    if len(y) != TRIALS_PER_SESSION:
        raise ValueError(f"{path}: expected {TRIALS_PER_SESSION} trials, found {len(y)}")
    if not np.array_equal(np.bincount(y, minlength=CLASSES), [50, 50]):
        raise ValueError(f"{path}: expected balanced labels, found {np.bincount(y)}")
    metadata = {"source_file": path.name, "events_file": events_path.name,
                "raw_channels": len(raw.ch_names),
                "selected_channels": list(CHANNELS), "raw_sfreq": fs,
                "sfreq": SFREQ, "phase": SOURCE_PHASE, "format": "NEMAR BIDS BDF"}
    raw.close()
    return x, y, metadata


def parse_subject(dataset_root: Path, subject: int):
    """Assemble the original whole-subject arrays in session 1 then 2 order."""
    if subject not in SUBJECTS:
        raise ValueError(subject)
    dataset_root = Path(dataset_root)
    xs, ys, sessions, metadata = [], [], [], []
    for session in SESSIONS:
        path = dataset_root / relative_bids_path(subject, session, "eeg.bdf")
        events = dataset_root / relative_bids_path(subject, session, "events.tsv")
        if not path.is_file() or not events.is_file():
            raise FileNotFoundError(path if not path.is_file() else events)
        x, y, record = parse_session(path, events)
        xs.append(x)
        ys.append(y)
        sessions.append(np.full(len(y), session, np.int8))
        metadata.append(record)
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(sessions), metadata


def build_cache(dataset_root: Path, cache_root: Path, subjects: Iterable[int] = SUBJECTS) -> dict:
    """Export the existing whole-subject LOSO layout from a raw_bids root."""
    dataset_root, cache_root = Path(dataset_root), Path(cache_root)
    subjects = tuple(subjects)
    if not subjects or any(subject not in SUBJECTS for subject in subjects):
        raise ValueError("OpenBMI subjects must be in 1..54")
    cache_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for subject in subjects:
        x, y, sessions, metadata = parse_subject(dataset_root, subject)
        destination = cache_root / f"subject{subject:02d}.npz"
        temporary = destination.with_suffix(".tmp.npz")
        np.savez(temporary, x=x, y=y, session=sessions, metadata_json=json.dumps(metadata))
        temporary.replace(destination)
        rows.append({"subject": subject, "path": destination.name})
    # Completeness describes the requested export, not any stale files nearby.
    manifest = {
        "status": "complete" if set(subjects) == set(SUBJECTS) else "partial",
        "protocol": PROTOCOL_ID, "subjects": rows, "channels": list(CHANNELS),
        "window_samples": WINDOW_SAMPLES, "sfreq": SFREQ, "source_phase": SOURCE_PHASE,
    }
    temporary_manifest = cache_root / "manifest.json.tmp"
    temporary_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary_manifest.replace(cache_root / "manifest.json")
    return manifest
