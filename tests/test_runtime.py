import numpy as np
import pytest
import torch

from trace_inference.runtime import TRACEPredictor


@pytest.mark.parametrize("kind,dtype,shape", [
    ("elementwise", "float64", (22, 1000)),
    ("channel", "float64", (22,)),
    ("elementwise", "float32", (1, 20, 1000)),
    ("channel", "float32", (3,)),
])
def test_frozen_normalization(kind, dtype, shape):
    channels = shape[-2] if kind == "elementwise" else shape[0]
    numpy_dtype = np.dtype(dtype)
    rng = np.random.default_rng(3)
    raw = rng.standard_normal((2, 1, channels, 1000)).astype(numpy_dtype)
    mean = rng.standard_normal(shape).astype(numpy_dtype)
    scale = (np.abs(rng.standard_normal(shape)) + 0.5).astype(numpy_dtype)
    runner = TRACEPredictor.__new__(TRACEPredictor)
    runner.bundle = {"channels": channels, "normalization": {
        "kind": kind, "dtype": dtype, "mean": torch.from_numpy(mean), "scale": torch.from_numpy(scale)}}
    if kind == "channel":
        expected = (raw - mean[None, None, :, None]) / scale[None, None, :, None]
    else:
        expected = (raw - mean.reshape(1, 1, channels, 1000)) / scale.reshape(1, 1, channels, 1000)
    assert np.array_equal(runner.normalize(raw), expected.astype(np.float32))
