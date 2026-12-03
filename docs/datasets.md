# Datasets and input conventions

Download EEG recordings from their official providers. They are not included
in the code or pretrained-weight archives.

## BCI Competition IV 2a

Source: [BCI Competition IV](https://www.bbci.de/competition/iv/download/).
Place the GDF files in `<DATA_ROOT>/gdf/` and the evaluation label MAT files in
`<DATA_ROOT>/true_labels/`. Files placed directly in `<DATA_ROOT>` are also
accepted by the 2a converter.

```bash
trace-prepare-data --dataset bcic2a --dataset-root <DATA_ROOT> --cache-root <CACHE_ROOT>
```

The cache retains 22 EEG channels in recorded order, microvolts, float64,
250 Hz, and 1,001 samples from cue onset. The model uses the first 1,000
samples. Do not round this cache to float32 before frozen normalization.
Classes: `0=left hand`, `1=right hand`, `2=feet`, `3=tongue`.
LOSO evaluates both T and E of the held-out subject; cross-session evaluates E.

## BCI Competition IV 2b

Source: [BCI Competition IV](https://www.bbci.de/competition/iv/download/).
Place GDF files in `<DATA_ROOT>/gdf/` and official label MAT files in
`<DATA_ROOT>/true_labels/`.

```bash
trace-prepare-data --dataset bcic2b --dataset-root <DATA_ROOT> --cache-root <CACHE_ROOT>
```

Inputs are C3/Cz/C4, microvolts, float32, 250 Hz, 1,000 samples from cue onset.
Classes: `0=left hand`, `1=right hand`. Both evaluation protocols use sessions
04E and 05E as target trials; their released normalization and learned weights
come from the corresponding protocol's permitted source data.

## OpenBMI

Dataset: [OpenBMI](https://doi.org/10.5524/100542).
The converters use the [NEMAR nm000338](https://nemar.org/dataexplorer/detail?dataset_id=nm000338)
v1.0.5 BIDS representation of the offline MI phase (`EEG_MI_train`). Keep the
provider's `sub-*/ses-*/eeg/*_eeg.bdf` and matching `*_events.tsv` layout.
Set `<BIDS_ROOT>` to the directory containing `sub-1`, `sub-2`, etc.

```bash
trace-prepare-data --dataset openbmi --dataset-root <BIDS_ROOT> --cache-root <OPENBMI_LOSO_CACHE>
trace-prepare-data --dataset openbmi --protocol cross_session --subject-cache-root <OPENBMI_LOSO_CACHE> --cache-root <OPENBMI_CS_CACHE>
```

Alternatively, cross-session preparation accepts `--dataset-root <BIDS_ROOT>`
directly instead of `--subject-cache-root`.

The converter preserves event order, selects a four-second cue-onset window,
and resamples from 1,000 to 250 Hz using `scipy.signal.resample_poly`. MNE's volt
units are retained (not converted to microvolts). Output is float32.

Channel order:

```text
FC5 FC3 FC1 FC2 FC4 FC6
C5 C3 C1 Cz C2 C4 C6
CP5 CP3 CP1 CPz CP2 CP4 CP6
```

Classes: `0=right hand`, `1=left hand` (different from BCI-IV-2b).
LOSO evaluates both offline sessions (200 trials/subject). Cross-session
evaluates session 2 (100 trials/subject). The physical session split was
compared against the deployed aligned caches for all 54 subjects and both
sessions: signal arrays, labels, dtypes and order were identical.

## Custom recordings

`trace-predict` accepts raw EEG NPZ inputs but does not infer montage, units,
sampling rate, cue alignment, or class labels from arbitrary recordings.
Match the selected checkpoint's dataset convention. The released benchmark
weights do not establish accuracy on a new acquisition system or subject.
