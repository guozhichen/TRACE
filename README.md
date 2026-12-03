# TRACE

Pretrained TRACE models for motor-imagery EEG decoding on BCI Competition IV 2a,
BCI Competition IV 2b, and OpenBMI.

This repository provides pretrained TRACE models, the optimized inference
implementation, and scripts for reproducing decoding performance, parameter
counts, and active MACs. The complete training code and reproduction pipeline
will be released upon acceptance of the paper.

## Installation

Python 3.10 or newer is required. Inference works on CPU or CUDA with standard
PyTorch; no separate Mamba CUDA extension is required.

```bash
git clone https://github.com/guozhichen/TRACE.git
cd TRACE
python -m pip install -e ".[data]"
```

## Pretrained models

Download one dataset/protocol, or omit the filters to download all models:

```bash
trace-download --dataset bcic2a --protocol loso --output-root .
```

The release contains 432 frozen fold/replica checkpoints across three datasets
and two protocols. Each checkpoint includes the normalization statistics,
selected residual readout, and frozen route gains needed for inference.
There is no fitting step. Downloaded models are placed in `models/`.

While the repository is private, downloads require access to the repository and
a `GH_TOKEN` or `GITHUB_TOKEN` environment variable with read access to its
contents. Once public, the same command works without authentication. Assets
can also be downloaded from [Releases](https://github.com/guozhichen/TRACE/releases/tag/inference-v1).

## Evaluate a benchmark

Download EEG recordings separately and prepare the matching cache as described
in [Datasets](docs/datasets.md). Then evaluate the released checkpoints:

```bash
trace-evaluate --dataset bcic2a --protocol loso --cache-root <CACHE_ROOT> --weights-root models --output-root outputs/bcic2a_loso --device cpu
```

Use `--device cuda:0` for GPU inference. The optimized FP32 graph is the default;
`--graph reference` runs the reference graph with the same weights and gains.
`--subjects 1 --replicas 1` evaluates a single checkpoint.

Outputs contain per-subject/per-replica confusion matrices, Accuracy (%),
Macro-F1 (0–1), and Cohen's kappa. The aggregate first averages replicas within
each subject, then reports the subject mean and sample SD (`ddof=1`). It does
not pool trials or ensemble predictions across replicas.

Verified optimized-graph results and per-checkpoint metrics are available in
[Results](docs/results.md) and [results.json](docs/results.json).

## Predict an input file

An NPZ input contains `x` with shape `[trials, channels, samples]` or
`[trials, 1, channels, samples]`. Signals must follow the selected dataset's
units, channel order, and time window. Optional `y` contains zero-based labels.
The checkpoint applies its frozen normalization internally.

```bash
trace-predict --checkpoint models/bcic2a/loso/replica1/subject01.pt --input <TRIALS.npz> --output outputs/predictions.npz
```

For LOSO benchmark reproduction, use the checkpoint for the corresponding
held-out subject. Cross-session checkpoints use that subject's permitted
source session. These are not a single universal checkpoint.

## Parameters and active MACs

```bash
trace-profile --checkpoint models/bcic2a/loso/replica1/subject01.pt --graph both --output outputs/profile.json
```

The profiler executes both graphs on one 1,000-sample trial and counts their
actual operators. The binary reference reuses deterministic route features
(CSE-normalized reference). Parameter counts include registered parameters,
not prepared inference buffers. See [Complexity](docs/complexity.md) for the
paper's counting convention and the excluded operation categories.

The optimized graph uses frontend reassociation, selected-frequency spectral
statistics, Parseval covariance, and degree-31 consumer projections. It uses
the same frozen learned parameters as the reference; it is not an INT8 or
online-adaptation release. Small numerical differences between graphs can
change predictions near decision boundaries. Hardware and PyTorch versions may
also affect floating-point results.

## Repository contents

- `src/trace_eeg`: frozen model architecture and optimized inference
- `src/trace_inference`: checkpoint loading, downloads, prediction, evaluation
- `src/trace_data`: dataset preparation and target cache readers
- `src/trace_reproduce`: metrics and executed-operator MAC profiling
- `docs`: dataset protocols, complexity scope, and verification results
- `tests`: inference and reproduction checks

Raw EEG, training routines, optimizer states, hyperparameter searches, OOF
gain fitting, and internal experiment history are not included.

## Release status

This is an inference-only release. The repository remains private during
submission preparation and will be made public after submission. Complete
training code will follow upon acceptance. Licensing and citation information
will be finalized with the public release; no third-party dataset is licensed
or redistributed by this repository.
