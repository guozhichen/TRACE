# Verified optimized inference

The pretrained inference release was evaluated without training, readout
fitting, gain fitting, or checkpoint selection. All 432 checkpoints reproduce
the correct-prediction counts recorded by the original optimized-graph replay
over 88,968 held-out trial predictions.

## Decoding performance

Values are subject means ± sample SD after averaging the three replicas
within each subject. This is the optimized FP32/D31 inference graph, not the
reference graph or an online-calibrated/quantized model.

| Dataset | Protocol | Accuracy (%) | Macro-F1 (%) | Kappa |
|---|---|---:|---:|---:|
| BCI-IV-2a | LOSO | 66.17 ± 7.51 | 65.28 ± 8.02 | 0.549 ± 0.100 |
| BCI-IV-2a | Cross-session | 84.16 ± 7.56 | 84.11 ± 7.55 | 0.789 ± 0.101 |
| BCI-IV-2b | LOSO | 80.60 ± 10.29 | 80.40 ± 10.35 | 0.612 ± 0.206 |
| BCI-IV-2b | Cross-session | 86.42 ± 7.82 | 86.35 ± 7.87 | 0.728 ± 0.156 |
| OpenBMI | LOSO | 80.09 ± 9.96 | 79.65 ± 10.57 | 0.602 ± 0.199 |
| OpenBMI | Cross-session | 68.36 ± 13.80 | 66.16 ± 15.64 | 0.367 ± 0.276 |

[results.json](results.json) contains full-precision group statistics,
subject means, and each checkpoint's confusion matrix and classification
metrics. Its Macro-F1 values use a 0–1 scale; the table above multiplies them
by 100. These results do not use trial pooling or prediction ensembling.

## Implementation checks

- Six representative dataset/protocol cases matched the original optimized
  implementation bit-for-bit on the checked logits (16 trials per case).
- The public package was built as a wheel and installed into a separate
  environment. Profiling and real-data CLI evaluation ran outside the source
  and historical development directories.
- Executed parameter and active-MAC counts from released weights matched the
  paper for all three datasets; see [Complexity](complexity.md).
- OpenBMI session splitting matched the deployed aligned caches for all
  54 subjects × two sessions, including signal values, labels, dtype and order.
- Authenticated download from the private GitHub Release was tested.
- Version 0.2.1 adds two regression tests for the fixed electrode graphs.
  The suite passes all 47 tests.

Scope and numerical checks are recorded in [verification.json](verification.json).
Floating-point library, hardware and batch-size differences may cause small
numerical deviations, especially for trials close to a decision boundary.
