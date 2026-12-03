# Complexity reproduction

Run `trace-profile` with a released checkpoint. Models and prepared spectral
and polynomial constants are loaded before the measured forward. The profiler
counts the operators executed by the selected graph; expected totals are not
substituted for measurements.

## Counting convention

One multiply accumulated into an output is one MAC. Inputs are one trial at
250 Hz with 1,000 samples and the dataset's 22, 3, or 20 EEG channels.

Included: executed convolutions, linear projections, and direct
`einsum`/`matmul`/`bmm` contractions, including the consumer projections.

Excluded: dataset preprocessing, pooling, normalization, scalar nonlinearities,
FFT/DCT or selected trigonometric transforms, covariance formation, and matrix
functions, including the degree-31 matrix recurrence. Excluded contractions
are retained as separate categories in the profiler output.

Active MACs are not total arithmetic operations or wall-clock latency.
The report does not convert transforms or matrix functions into estimated MACs.

## Reference graph

The binary reference uses common-subexpression elimination (CSE): features
needed by the residual correction are reused rather than recomputed. Ordinary
feature reuse is therefore not credited as an optimization gain.

| Dataset | Registered parameters | Reference active MACs (M) | Optimized active MACs (M) |
|---|---:|---:|---:|
| BCI-IV-2a | 28,741 | 48.469 | 7.666 |
| BCI-IV-2b | 18,985 | 7.113 | 5.067 |
| OpenBMI | 22,385 | 44.109 | 7.308 |

These are the paper's reference values for verification. The command output
reports the live count and a per-operation ledger. Parameter tensors are
unchanged between the reference and optimized inference graphs; prepared
buffers and folded constants are not additional learned parameters.
