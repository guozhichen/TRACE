"""Recording constants; legacy IDs identify compatible cache manifests."""

from pathlib import Path

PROTOCOL_ID = "trace_mamba_openbmi_strict_loso_offline_mi_replica1_v1"
SUBJECTS = tuple(range(1, 55))
SESSIONS = (1, 2)
SOURCE_PHASE = "EEG_MI_train"
CHANNELS = (
    "FC5", "FC3", "FC1", "FC2", "FC4", "FC6",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
)
NUM_CHANNELS = len(CHANNELS)
RAW_SFREQ = 1000
SFREQ = 250
WINDOW_SAMPLES = 1000
TRIALS_PER_SESSION = 100
CLASSES = 2
NEMAR_VERSION = "v1.0.5"
NEMAR_MANIFEST_URL = f"https://data.nemar.org/nm000338/{NEMAR_VERSION}/manifest.json"


def bids_stem(subject: int, session: int) -> str:
    if subject not in SUBJECTS or session not in SESSIONS:
        raise ValueError((subject, session))
    return f"sub-{subject}_ses-{session}_task-imagery_acq-train_run-1"


def relative_bids_path(subject: int, session: int, suffix: str) -> Path:
    return Path(f"sub-{subject}") / f"ses-{session}" / "eeg" / (
        f"{bids_stem(subject, session)}_{suffix}"
    )
