# TRACE data API

For official links, recording layouts and preparation commands, see
[the dataset guide](../../docs/datasets.md).

`trace_data` loads raw target trials without fitting normalization or importing
model code. NPZ loading needs only NumPy. MNE and SciPy are loaded lazily for
recording conversion. The inference runtime applies checkpoint normalization.

```python
from trace_data import load_target
x, y = load_target("bcic2a", "cross_session", 1, cache_root)
```

`dataset`: `bcic2a`, `bcic2b`, `openbmi` (aliases: `2a`, `2b`).
`protocol`: `loso`, `cross_session` (aliases: `cross-session`, `cs`, `tte`).
`subject`: integer 1..9 for 2a/2b, 1..54 for OpenBMI. `cache_root`
points directly to the selected cache directory.

| Dataset / protocol | Target files and order, illustrated for subject 1 | Raw x |
|---|---|---|
| 2a LOSO | `A01T.npz`, then `A01E.npz` | (576,22,1000), float64 |
| 2a cross-session | `A01E.npz` | (288,22,1001), float64 |
| 2b either protocol | `B0104E.npz`, then `B0105E.npz` | (N,1,3,1000), float32 |
| OpenBMI LOSO | `subject01.npz`, both sessions in cached order | (200,1,20,1000), float32 |
| OpenBMI cross-session | `subject01_session2.npz` | (100,1,20,1000), float32 |

Signals retain the canonical cache dtype. Labels are zero-based int64.
2a LOSO crops each session before concatenation. 2a cross-session retains
1001 raw samples so the runtime can normalize, convert to float32, then crop
to 1000 in the original order.

CLI entry point: `trace-prepare-data = trace_data.prepare:main`.
Both `trace-prepare-data --dataset ...` and
`python -m trace_data prepare --dataset ...` are supported.
`--subjects` limits an export.

OpenBMI CS preparation accepts either official BIDS via `--dataset-root` or
a locked whole-subject cache via `--subject-cache-root`. It writes physical
session-2 target files using the same deterministic session mask. It needs no
private aligned reference. The release owner verified all 54 subjects and
both sessions against deployed aligned caches on server 06: 108 comparisons,
identical signals, labels, dtypes and order, maximum absolute difference 0.
The dataset guide records this accepted preparation boundary.

Default CS loading reads physical session-2 files. To explicitly load a whole
cache instead:

```python
x, y = load_target(
    "openbmi", "cross_session", 1, whole_subject_cache,
    openbmi_layout="subject",
)
```

`verify_openbmi_target(subject, subject_cache_root, aligned_cache_root)` and
the CLI `verify-openbmi` command remain optional tools for comparing cache
pairs. They are not prerequisites for preparation or inference.
