"""Create the BCI Competition IV 2a cache used by TRACE."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


SUBJECTS = range(1, 10)
SESSIONS = ("T", "E")
CHANNELS = 22
TRIALS = 288
SAMPLES = 1001
SFREQ = 250.0
CLASS_EVENTS = ("769", "770", "771", "772")


def _find_file(root: Path, name: str, subdirectories: tuple[str, ...]) -> Path:
    candidates = [root / name, *(root / directory / name for directory in subdirectories)]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    locations = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"could not find {name}; checked {locations}")


def _official_labels(path: Path) -> np.ndarray:
    from scipy.io import loadmat

    payload = loadmat(path)
    for key in ("classlabel", "label", "true_y"):
        if key in payload:
            labels = np.asarray(payload[key]).reshape(-1).astype(np.int64) - 1
            break
    else:
        raise KeyError(f"{path.name}: no supported label field")
    if labels.shape != (TRIALS,) or not np.isin(labels, range(4)).all():
        raise ValueError(f"{path.name}: invalid labels")
    return labels


def _events_and_labels(raw, session: str, label_path: Path | None):
    import mne

    events, event_ids = mne.events_from_annotations(raw, verbose="ERROR")
    class_ids = {
        label: next(
            (value for name, value in event_ids.items() if event in name),
            None,
        )
        for label, event in enumerate(CLASS_EVENTS)
    }
    if all(value is not None for value in class_ids.values()):
        selected = mne.pick_events(events, include=list(class_ids.values()))
        reverse = {value: label for label, value in class_ids.items()}
        labels = np.asarray([reverse[int(event[2])] for event in selected], dtype=np.int64)
        return selected, labels

    unknown_id = next(
        (value for name, value in event_ids.items() if "783" in name),
        None,
    )
    if session != "E" or unknown_id is None or label_path is None:
        raise ValueError("expected class events 769-772 or evaluation event 783")
    selected = mne.pick_events(events, include=[unknown_id])
    return selected, _official_labels(label_path)


def export_session(gdf_path: Path, session: str, label_path: Path | None):
    import mne

    raw = mne.io.read_raw_gdf(gdf_path, preload=True, verbose="ERROR")
    raw.pick(raw.ch_names[:CHANNELS])
    raw.apply_function(lambda values: values * 1e6, channel_wise=False)
    if float(raw.info["sfreq"]) != SFREQ:
        raw.resample(SFREQ)

    events, labels = _events_and_labels(raw, session, label_path)
    epochs = mne.Epochs(
        raw,
        events,
        tmin=0.0,
        tmax=4.0,
        baseline=None,
        preload=True,
        verbose="ERROR",
    )
    signals = np.asarray(epochs.get_data())
    if signals.shape != (TRIALS, CHANNELS, SAMPLES):
        raise ValueError(f"{gdf_path.name}: unexpected shape {signals.shape}")
    if signals.dtype != np.float64 or not np.isfinite(signals).all():
        raise ValueError(f"{gdf_path.name}: expected finite float64 epochs")
    if labels.shape != (TRIALS,):
        raise ValueError(f"{gdf_path.name}: unexpected label shape {labels.shape}")
    return signals, labels


def build_cache(dataset_root: Path, cache_root: Path, subjects=SUBJECTS) -> dict:
    dataset_root, cache_root = Path(dataset_root), Path(cache_root)
    subjects = tuple(subjects)
    if not subjects or any(subject not in SUBJECTS for subject in subjects):
        raise ValueError("2a subjects must be in 1..9")
    cache_root.mkdir(parents=True, exist_ok=True)
    records = []
    for subject in subjects:
        for session in SESSIONS:
            stem = f"A{subject:02d}{session}"
            gdf_path = _find_file(
                dataset_root,
                f"{stem}.gdf",
                ("gdf", "BCICIV_2a_gdf"),
            )
            label_path = None
            if session == "E":
                label_path = _find_file(
                    dataset_root,
                    f"{stem}.mat",
                    ("true_labels", "labels"),
                )
            signals, labels = export_session(gdf_path, session, label_path)
            destination = cache_root / f"{stem}.npz"
            temporary = destination.with_name(destination.name + ".tmp.npz")
            np.savez(temporary, x=signals, y=labels)
            temporary.replace(destination)
            records.append(
                {
                    "subject": subject,
                    "session": session,
                    "cache": destination.name,
                    "class_counts": [int((labels == label).sum()) for label in range(4)],
                }
            )

    audit = {
        "status": "PASS",
        "dataset": "BCI Competition IV 2a",
        "shape": [TRIALS, CHANNELS, SAMPLES],
        "dtype": "float64",
        "sampling_frequency": SFREQ,
        "window_seconds": [0.0, 4.0],
        "scale": "microvolts",
        "sessions": records,
    }
    (cache_root / "export_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n",
        encoding="utf-8",
    )
    return audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build_cache(args.dataset_root, args.cache_root), indent=2))


if __name__ == "__main__":
    main()
