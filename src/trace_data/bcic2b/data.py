"""Official BCIC-IV-2b cache geometry and session reader."""
from pathlib import Path
import json
import numpy as np

SUBJECTS = tuple(range(1, 10))
TEST_SESSIONS = ("04E", "05E")
ALL_SESSIONS = ("01T", "02T", "03T", "04E", "05E")
EEG_CHANNELS = ("EEG:C3", "EEG:Cz", "EEG:C4")
SFREQ = 250
WINDOW_SAMPLES = 1000
CLASSES = 2

class BCIC2bCache:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        manifest_path = self.root / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"cache is not prepared: {manifest_path}")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            self.manifest.get("window_samples") != WINDOW_SAMPLES
            or self.manifest.get("channels") != list(EEG_CHANNELS)
        ):
            raise ValueError("cache manifest does not match the locked 2b protocol")

    def load(self, subject: int, session: str) -> tuple[np.ndarray, np.ndarray]:
        if subject not in SUBJECTS or session not in ALL_SESSIONS:
            raise ValueError((subject, session))
        path = self.root / f"B{subject:02d}{session}.npz"
        with np.load(path, allow_pickle=False) as archive:
            x = np.ascontiguousarray(archive["x"])
            y = archive["y"]
        if y.ndim != 1 or not np.issubdtype(y.dtype, np.integer):
            raise ValueError(f"{path}: expected integer vector labels")
        y = np.ascontiguousarray(y, dtype=np.int64)
        if x.shape != (len(y), 1, 3, WINDOW_SAMPLES):
            raise ValueError(f"{path}: shape mismatch x={x.shape} y={y.shape}")
        if y.size and (y.min() < 0 or y.max() >= CLASSES):
            raise ValueError(f"{path}: invalid labels {np.unique(y)}")
        return x, y
