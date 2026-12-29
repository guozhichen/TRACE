# TRACE

Optimized inference code and pretrained models for motor-imagery EEG decoding
on BCI Competition IV 2a, BCI Competition IV 2b, and OpenBMI.

The complete training code will be released upon acceptance of the paper.

## Installation

Python 3.10 or newer and PyTorch are required. CPU and CUDA inference are
supported; no separate Mamba CUDA extension is needed.

```bash
git clone https://github.com/guozhichen/TRACE.git
cd TRACE
python -m pip install -e ".[data]"
```

## Pretrained models

```bash
trace-download --dataset bcic2a --protocol loso --output-root .
```

Omit the dataset and protocol filters to download all models. Weights are also
available from [Releases](https://github.com/guozhichen/TRACE/releases/tag/inference-v1).
Each checkpoint includes the normalization statistics and frozen scoring
parameters needed for inference.

Use version 0.2.1 or later with the original `inference-v1` weights. It fixes
the [electrode neighbourhoods](src/trace_eeg/_topology.py) for BCI IV 2a and
OpenBMI so that ties between equally distant electrodes are resolved the
same way on every platform. Existing weights do not need to be downloaded again.

## Evaluation

Download and prepare the recordings following [Datasets](docs/datasets.md).
EEG recordings are not redistributed.

```bash
trace-evaluate --dataset bcic2a --protocol loso --cache-root data/bcic2a --weights-root models --output-root outputs/bcic2a_loso
```

Use `--device cuda:0` for GPU inference, or `--subjects 1 --replicas 1` for a
single checkpoint. The optimized graph is the default; `--graph reference`
runs the reference graph with the same weights.

The output includes accuracy, Macro-F1, kappa, and confusion matrices.
Replicas are averaged within subject before calculating the subject mean and
sample SD. See [Results](docs/results.md) for verified results and
[per-checkpoint metrics](docs/results.json).

## Prediction

```bash
trace-predict --checkpoint models/bcic2a/loso/replica1/subject01.pt --input data/trials.npz --output outputs/predictions.npz
```

The input NPZ contains `x` with shape `[trials, channels, samples]` or
`[trials, 1, channels, samples]`. Match the selected dataset's channel order,
units, sampling rate, and trial window described in [Datasets](docs/datasets.md).
Normalization is applied from the checkpoint.

## Parameters and MACs

```bash
trace-profile --checkpoint models/bcic2a/loso/replica1/subject01.pt --graph both --output outputs/profile.json
```

The command reports registered parameters and executed active MACs for one
1,000-sample trial. The counting convention and reference/optimized comparison
are described in [Complexity](docs/complexity.md).

## License

The [TRACE Research License](LICENSE) covers the inference code and pretrained
weights. It allows local use and modification for noncommercial research and
teaching. Commercial use and redistribution require written permission.
