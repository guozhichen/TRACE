"""Load a self-contained checkpoint and apply its frozen inference rule."""
from pathlib import Path

import numpy as np
import torch

from trace_eeg.optimized import materialize_constraints, prepare_optimized, reference_components

ROUTES = ("A", "E", "M", "T", "C", "R")


def build_model(bundle, device="cpu"):
    state = bundle["state_dict"]
    dataset = bundle["dataset"]
    if dataset == "bcic2a":
        from trace_eeg.bcic2a.model import TRACE
        model = TRACE(state["parent.connectivity_branch.descriptor_mean"],
                      state["parent.connectivity_branch.descriptor_std"],
                      state["topology_descriptor_mean"], state["topology_descriptor_std"])
    else:
        if dataset == "bcic2b":
            from trace_eeg.bcic2b.model import TRACE2b as Outer, TRACE2bTrunk as Trunk
        elif dataset == "openbmi":
            from trace_eeg.openbmi.model import TRACEOpenBMI as Outer, TRACEOpenBMITrunk as Trunk
        else:
            raise ValueError(f"unsupported dataset: {dataset}")
        trunk = Trunk(state["trunk.parent.connectivity_branch.descriptor_mean"],
                      state["trunk.parent.connectivity_branch.descriptor_std"],
                      state["trunk.topology_descriptor_mean"], state["trunk.topology_descriptor_std"])
        model = Outer(trunk, state["readout.weight"], state["readout_indices"])
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()
    model.requires_grad_(False)
    materialize_constraints(model)
    return model


class TRACEPredictor:
    """Frozen raw-EEG -> class-score interface for one dataset/protocol/fold.

    Input units and channel order must match the selected dataset converter.
    ``predict`` normalizes using released statistics. ``normalized_logits``
    instead accepts already-normalized input, for numerical verification.
    """

    def __init__(self, checkpoint, *, device="cpu", graph="optimized"):
        if graph not in ("reference", "optimized"):
            raise ValueError("graph must be reference or optimized")
        self.device = torch.device(device)
        self.bundle = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
        if self.bundle.get("format_version") != 1:
            raise ValueError("expected a TRACE inference-v1 checkpoint")
        self.dataset = self.bundle["dataset"]
        self.protocol = self.bundle["protocol"]
        self.graph = graph
        self.model = build_model(self.bundle, self.device)
        self.gains = self.bundle["route_gains"].to(self.device)
        if tuple(self.gains.shape) != (6,) or not torch.isfinite(self.gains).all():
            raise ValueError("expected six finite frozen route gains")
        self.class_names = tuple(self.bundle["class_names"])
        self.batch_size = 6 if self.dataset == "bcic2a" else 8
        self._forward = (prepare_optimized(self.model, self.dataset, self.device)
                         if graph == "optimized" else
                         lambda x: reference_components(self.model, x, self.dataset))

    def normalize(self, values):
        normalization = self.bundle["normalization"]
        dtype = np.float64 if normalization["dtype"] == "float64" else np.float32
        x = np.asarray(values, dtype=dtype)
        if x.ndim == 3:
            x = x[:, None]
        channels = self.bundle["channels"]
        if x.ndim != 4 or x.shape[1:3] != (1, channels) or x.shape[-1] < 1000:
            raise ValueError(f"expected [trials,1,{channels},1000] or [trials,{channels},1000]")
        x = x[..., :1000]
        mean = normalization["mean"].numpy()
        scale = normalization["scale"].numpy()
        if normalization["kind"] == "channel":
            mean, scale = mean.reshape(1, 1, channels, 1), scale.reshape(1, 1, channels, 1)
        elif normalization["kind"] == "elementwise":
            mean, scale = mean.reshape(1, 1, channels, 1000), scale.reshape(1, 1, channels, 1000)
        else:
            raise ValueError("unknown frozen normalization layout")
        if not np.isfinite(x).all() or not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError("non-finite input or invalid frozen normalization")
        return np.ascontiguousarray((x - mean) / scale, dtype=np.float32)

    @torch.inference_mode()
    def normalized_logits(self, values):
        x = torch.as_tensor(values, dtype=torch.float32, device=self.device)
        if x.ndim == 3:
            x = x[:, None]
        payload = self._forward(x)
        if self.protocol == "loso":
            return payload["final_logits"]
        return sum(gain * payload[key] for gain, key in zip(self.gains, ROUTES))

    @torch.inference_mode()
    def predict(self, values, *, batch_size=None):
        x = self.normalize(values)
        size = self.batch_size if batch_size is None else int(batch_size)
        if size < 1 or len(x) == 0:
            raise ValueError("a positive batch size and nonempty input are required")
        logits = np.concatenate([
            self.normalized_logits(x[start:start + size]).cpu().numpy()
            for start in range(0, len(x), size)
        ])
        return {"prediction": logits.argmax(1), "logits": logits,
                "class_names": self.class_names}
