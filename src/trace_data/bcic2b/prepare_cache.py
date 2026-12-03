"""Prepare the locked BCIC-IV-2b cache from official GDF/MAT files.

This utility records only the protocol metadata needed for reproduction.  It
requires optional packages ``mne`` and ``scipy``; cache loading
only needs the resulting NPZ cache.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .data import (
    ALL_SESSIONS, CLASSES, EEG_CHANNELS, SFREQ, SUBJECTS, WINDOW_SAMPLES,
)


def official_labels(path: Path) -> np.ndarray:
    from scipy.io import loadmat

    payload = loadmat(path)
    if "classlabel" not in payload:
        raise KeyError(f"{path} has no classlabel field")
    labels = np.asarray(payload["classlabel"]).reshape(-1).astype(np.int64) - 1
    if labels.size == 0 or labels.min() < 0 or labels.max() >= CLASSES:
        raise ValueError(f"invalid labels in {path}: {np.unique(labels)}")
    return labels


def export_one(gdf_path: Path, label_path: Path):
    import mne

    raw = mne.io.read_raw_gdf(gdf_path, preload=True, verbose="ERROR")
    if float(raw.info["sfreq"]) != SFREQ:
        raise ValueError(f"{gdf_path}: sfreq={raw.info['sfreq']}")
    if tuple(raw.ch_names[:3]) != EEG_CHANNELS:
        raise ValueError(f"{gdf_path}: channels={raw.ch_names[:3]}")
    descriptions = np.asarray(raw.annotations.description)
    cue_mask = np.isin(descriptions, ("769", "770", "783"))
    cue_onsets = np.asarray(raw.annotations.onset)[cue_mask]
    cue_descriptions = descriptions[cue_mask]
    order = np.argsort(cue_onsets, kind="stable")
    cue_onsets = cue_onsets[order]
    cue_descriptions = cue_descriptions[order]
    labels = official_labels(label_path)
    if len(cue_onsets) != len(labels):
        raise ValueError(f"{gdf_path}: cues={len(cue_onsets)} labels={len(labels)}")
    if np.all(np.isin(cue_descriptions, ("769", "770"))):
        gdf_labels = np.asarray(
            [0 if value == "769" else 1 for value in cue_descriptions], dtype=np.int64
        )
        if not np.array_equal(gdf_labels, labels):
            raise ValueError(f"{gdf_path}: annotations disagree with official labels")
    picks = [raw.ch_names.index(channel) for channel in EEG_CHANNELS]
    signals = np.empty((len(labels), 1, 3, WINDOW_SAMPLES), dtype=np.float32)
    for index, onset in enumerate(cue_onsets):
        start = int(raw.time_as_index(float(onset), use_rounding=True)[0])
        stop = start + WINDOW_SAMPLES
        trial = raw.get_data(picks=picks, start=start, stop=stop) * 1e6
        if trial.shape != (3, WINDOW_SAMPLES) or not np.isfinite(trial).all():
            raise ValueError(f"{gdf_path}: invalid trial {index}")
        signals[index, 0] = trial.astype(np.float32, copy=False)
    metadata = {
        "file": gdf_path.name, "samples": int(len(labels)),
        "class_counts": [int((labels == value).sum()) for value in range(CLASSES)],
        "shape": list(signals.shape), "sfreq": SFREQ,
        "artifact_annotations_retained": int(np.sum(descriptions == "1023")),
    }
    return signals, labels, metadata


def build_cache(dataset_root: Path, cache_root: Path, subjects=SUBJECTS):
    dataset_root, cache_root = Path(dataset_root), Path(cache_root)
    subjects = tuple(subjects)
    if not subjects or any(subject not in SUBJECTS for subject in subjects):
        raise ValueError("2b subjects must be in 1..9")
    cache_root.mkdir(parents=True, exist_ok=True)
    records = []
    for subject in subjects:
        for session in ALL_SESSIONS:
            stem = f"B{subject:02d}{session}"
            signals, labels, metadata = export_one(
                dataset_root / "gdf" / f"{stem}.gdf",
                dataset_root / "true_labels" / f"{stem}.mat",
            )
            destination = cache_root / f"{stem}.npz"
            temporary = destination.with_name(destination.name + ".tmp.npz")
            np.savez_compressed(temporary, x=signals, y=labels)
            temporary.replace(destination)
            records.append({"subject": subject, "session": session, **metadata})
    manifest = {
        "dataset": "BCI Competition IV-2b",
        "export": "TCFormer-aligned official GDF",
        "subjects": list(SUBJECTS), "sessions": list(ALL_SESSIONS),
        "channels": list(EEG_CHANNELS), "sfreq": SFREQ,
        "window_samples": WINDOW_SAMPLES,
        "window": "cue onset [0.0, 4.0) seconds",
        "filter": "none beyond acquisition-time filters in official GDF",
        "scale": "volts multiplied by 1e6 to microvolts",
        "artifact_policy": "retain event-1023 trials",
        "records": records,
    }
    (cache_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    args = parser.parse_args()
    build_cache(args.dataset_root, args.cache_root)


if __name__ == "__main__":
    main()
