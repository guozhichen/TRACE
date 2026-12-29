"""Regression checks for the spatial filters used by inference-v1."""

import pytest
import torch

from trace_eeg.bcic2a import model as bcic2a
from trace_eeg.openbmi import model as openbmi


@pytest.mark.parametrize("module, expected", [
    (bcic2a, [
        -18, -19, -4, -3, -2, -17, -5, 0, 0, 0, 0, 0, 5,
        17, 2, 2, 2, 19, 11, 2, 13, 12,
    ]),
    (openbmi, [
        -16, -11, -17, -22, -15, -26, 3, -1, -1, 0, 0, 0, -5,
        10, 15, 15, 15, 13, 15, 18,
    ]),
])
def test_release_spatial_filter(module, expected):
    graph = module.GRAPH_HIGHPASS
    n = module.CHANNELS
    assert graph.shape == (n, n)
    assert graph.dtype == torch.float32
    assert torch.all(graph.diag() == 1)
    assert torch.all((graph == -0.25).sum(dim=1) == 4)
    assert torch.all(torch.count_nonzero(graph, dim=1) == 5)

    # A channel ramp distinguishes the tied neighbours chosen on different
    # platforms. The expected response is from the original release, in quarters.
    ramp = torch.arange(n, dtype=torch.float32)
    torch.testing.assert_close(graph @ ramp, torch.tensor(expected) / 4, atol=0, rtol=0)
