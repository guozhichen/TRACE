"""Spatial filters for the inference-v1 checkpoints.

Rows follow the input channel order. The four zero-based indices in each
row are the neighbours used in the original release environment. Ties at
the fourth neighbour make sorting by distance platform-dependent.
"""

import torch


BCIC2A_NEIGHBOURS = (
    (2, 3, 4, 9),      # Fz
    (2, 6, 7, 8),      # FC3
    (0, 1, 3, 8),      # FC1
    (0, 2, 4, 9),      # FCz
    (0, 3, 5, 10),     # FC2
    (4, 10, 11, 12),   # FC4
    (1, 7, 8, 13),     # C5
    (1, 6, 8, 13),     # C3
    (2, 7, 9, 14),     # C1
    (3, 8, 10, 15),    # Cz
    (4, 9, 11, 16),    # C2
    (5, 10, 12, 17),   # C4
    (5, 10, 11, 17),   # C6
    (6, 7, 8, 14),     # CP3
    (8, 13, 15, 18),   # CP1
    (9, 14, 16, 19),   # CPz
    (10, 15, 17, 20),  # CP2
    (10, 11, 12, 16),  # CP4
    (13, 14, 15, 19),  # P1
    (15, 18, 20, 21),  # Pz
    (15, 16, 17, 19),  # P2
    (15, 18, 19, 20),  # POz
)

OPENBMI_NEIGHBOURS = (
    (1, 2, 6, 7),      # FC5
    (0, 2, 6, 7),      # FC3
    (1, 7, 8, 9),      # FC1
    (4, 9, 10, 11),    # FC2
    (3, 5, 11, 12),    # FC4
    (4, 11, 12, 19),   # FC6
    (0, 1, 7, 13),     # C5
    (1, 6, 8, 14),     # C3
    (2, 7, 9, 15),     # C1
    (2, 8, 10, 16),    # Cz
    (3, 9, 11, 17),    # C2
    (4, 10, 12, 18),   # C4
    (5, 11, 18, 19),   # C6
    (6, 7, 14, 15),    # CP5
    (6, 7, 13, 15),    # CP3
    (7, 8, 14, 16),    # CP1
    (8, 9, 15, 17),    # CPz
    (10, 11, 16, 18),  # CP2
    (10, 11, 17, 19),  # CP4
    (11, 12, 17, 18),  # CP6
)


def highpass_matrix(neighbours: tuple[tuple[int, ...], ...]) -> torch.Tensor:
    """Subtract the mean of each electrode's four neighbours."""
    graph = torch.eye(len(neighbours), dtype=torch.float32)
    for row, columns in enumerate(neighbours):
        graph[row, list(columns)] = -0.25
    return graph
