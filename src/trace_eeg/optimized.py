"""Consumer-sufficient frozen TRACE inference.

Call materialize_constraints(model) once after loading the original checkpoint,
then prepare_optimized(model, dataset, device) outside the scoring/profiling loop.
The prepared callable returns weighted A/E/M/T/C/R components before external
gains, plus final_logits with the validated replay's arithmetic grouping.
Use final_logits for LOSO; combine only ROUTES with external cross-session gains.

The degree-31 matrix-log projection and frontend reassociation are the published
frozen inference reformulation, with FP32 accumulation retained from the replay.
"""

from __future__ import annotations

import math
import types

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .bcic2a import model as bcic2a
from .bcic2b import model as bcic2b
from .openbmi import model as openbmi
from .constants import DEGREE, DOMAIN_HIGH, DOMAIN_LOW, ROUTES

BANDS = bcic2a.BANDS
COVARIANCE_ALLOCATION = bcic2a.COVARIANCE_ALLOCATION

def materialize_constraints(model: nn.Module) -> None:
    with torch.no_grad():
        for module in model.modules():
            if getattr(module, 'doWeightNorm', False):
                module.weight.data = torch.renorm(module.weight.data, p=2, dim=0, maxnorm=float(module.max_norm))

class _SelectedTemporalSpectralGate2a:
    """Selected-bin form of the current phase-uncorrected two-axis DCT gate."""

    def __init__(self, branch, time_length: int, channels: int, device: torch.device):
        dtype = torch.float32
        step = 250.0 / (2.0 * time_length)
        self.lo = int(8.0 / step)
        self.hi = int(30.0 / step)
        bins = torch.arange(self.lo, self.hi, dtype=dtype, device=device)
        omega = math.pi * bins / time_length
        alpha = torch.cos(omega / 2.0)
        sample = torch.arange(time_length, dtype=dtype, device=device)
        self.cosine = alpha[:, None] * torch.cos(omega[:, None] * (sample[None] + 0.5))
        self.sine = alpha[:, None] * torch.sin(omega[:, None] * (sample[None] + 0.5))
        self.kernel = branch.temp_conv.weight[:, 0, 0].detach().float()
        self.kernel_length = int(self.kernel.shape[-1])
        self.left_padding = (self.kernel_length - 1) // 2
        tap = torch.arange(self.kernel_length, dtype=dtype, device=device)
        phase = omega[:, None] * (self.left_padding - tap[None])
        self.response_cosine = torch.einsum('fr,kr->fk', self.kernel, torch.cos(phase))
        self.response_sine = -torch.einsum('fr,kr->fk', self.kernel, torch.sin(phase))
        self.outside_times = torch.tensor(list(range(-(self.kernel_length - 1 - self.left_padding), 0)) + list(range(time_length, time_length + self.left_padding)), dtype=torch.long, device=device)
        self.outside_basis = alpha[:, None] * torch.cos(omega[:, None] * (self.outside_times.float()[None] + 0.5))
        self.bn_scale = branch.bn.weight.detach().float() * torch.rsqrt(branch.bn.running_var.detach().float() + float(branch.bn.eps))
        self.bn_shift = branch.bn.bias.detach().float() - branch.bn.running_mean.detach().float() * self.bn_scale
        self.shift_response = self.cosine.sum(1)
        self.channels = channels
        self.time_length = time_length
        self.branch = branch

    def outside_outputs(self, values: torch.Tensor) -> torch.Tensor:
        raw = values[:, 0].float()
        outputs = []
        for outside_time in self.outside_times.tolist():
            value = torch.zeros((values.shape[0], self.kernel.shape[0], self.channels), dtype=torch.float32, device=values.device)
            for tap_index in range(self.kernel_length):
                input_index = outside_time + tap_index - self.left_padding
                if 0 <= input_index < self.time_length:
                    value.add_(raw[:, None, :, input_index] * self.kernel[None, :, None, tap_index])
            outputs.append(value)
        return torch.stack(outputs, dim=-1)

    def gain(self, values: torch.Tensor) -> torch.Tensor:
        raw = values[:, 0].float()
        raw_cosine = torch.einsum('bcn,kn->bck', raw, self.cosine)
        raw_sine = torch.einsum('bcn,kn->bck', raw, self.sine)
        selected_full = torch.einsum('fk,bck->bfck', self.response_cosine, raw_cosine) + torch.einsum('fk,bck->bfck', self.response_sine, raw_sine)
        boundary = torch.einsum('ke,bfce->bfck', self.outside_basis, self.outside_outputs(values))
        selected = (selected_full - boundary) * self.bn_scale[None, :, None, None]
        selected.add_(self.bn_shift[None, :, None, None] * self.shift_response[None, None, None])
        summed = selected.sum(2)
        square_sum = selected.square().sum(2)
        adjacent = (selected[:, :, :-1] * selected[:, :, 1:]).sum(2)
        endpoints = selected[:, :, 0].square() + selected[:, :, -1].square()
        power = (summed.square() / 44.0 + square_sum / 4.0 + adjacent / 4.0 + endpoints / 8.0).mean(-1)
        gate = self.branch.spectral_gate
        power = power.to(dtype=gate.fc1.weight.dtype)
        return 2.0 * torch.sigmoid(gate.fc2(torch.relu(gate.fc1(power))))

def chebyshev_coefficients(device: torch.device) -> torch.Tensor:

    def mapped_log(x: np.ndarray) -> np.ndarray:
        return np.log((DOMAIN_HIGH - DOMAIN_LOW) * x / 2.0 + (DOMAIN_HIGH + DOMAIN_LOW) / 2.0)
    coefficients = np.polynomial.chebyshev.chebinterpolate(mapped_log, DEGREE)
    return torch.from_numpy(coefficients).to(device=device, dtype=torch.float32)

class _D31ConsumerProjection2a:
    """Accumulate class projections during D31 instead of emitting log matrices."""

    def __init__(self, model: nn.Module, device: torch.device):
        head = model.core_routes.bandwise_covariance.head
        head_weight = head.weight.detach().float()
        head_bias = head.bias.detach().float()
        raw_mean = model.core_routes.bandwise_covariance.descriptor_mean.detach().float()
        raw_std = model.core_routes.bandwise_covariance.descriptor_std.detach().float().clamp_min(1e-06)
        topology_mean = model.topology_descriptor_mean[:2 * 253].detach().float()
        topology_std = model.topology_descriptor_std[:2 * 253].detach().float().clamp_min(1e-06)
        self.raw_weights = (head_weight / raw_std[None]).view(4, 3, 253).permute(1, 0, 2)
        self.raw_bias = head_bias - (head_weight * raw_mean[None] / raw_std[None]).sum(1)
        topology_head = head_weight.view(4, 3, 253)[:, :2]
        topology_mean = topology_mean.view(2, 253)
        topology_std = topology_std.view(2, 253)
        self.topology_weights = (topology_head / topology_std[None]).permute(1, 0, 2)
        self.topology_bias = head_bias[None] / 3.0 - (topology_head * topology_mean[None] / topology_std[None]).sum(2).transpose(0, 1)
        self.coefficients = chebyshev_coefficients(device)
        self.triangle = torch.triu_indices(22, 22, device=device)
        self.offdiagonal = self.triangle[0] != self.triangle[1]
        self.identity = torch.eye(22, device=device, dtype=torch.float32)

    def vector(self, matrix: torch.Tensor) -> torch.Tensor:
        vector = matrix[:, self.triangle[0], self.triangle[1]].clone()
        vector[:, self.offdiagonal] *= math.sqrt(2.0)
        return vector

    def projected_series(self, covariance: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        covariance = covariance.float()
        mean_variance = covariance.diagonal(dim1=1, dim2=2).mean(1).clamp_min(1e-06)
        shrunk = 0.95 * covariance / mean_variance[:, None, None] + 0.05 * self.identity[None]
        z = (2.0 * shrunk - (DOMAIN_LOW + DOMAIN_HIGH) * self.identity[None]) / (DOMAIN_HIGH - DOMAIN_LOW)
        previous = self.identity[None].expand_as(z)
        current = z
        output = self.coefficients[0] * F.linear(self.vector(previous), weight)
        output = output + self.coefficients[1] * F.linear(self.vector(current), weight)
        for degree in range(2, DEGREE + 1):
            following = 2.0 * (z @ current) - previous
            output = output + self.coefficients[degree] * F.linear(self.vector(following), weight)
            previous, current = (current, following)
        return output

    def apply(self, roles: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        raw_indices = (0, 2, 4)
        topology_indices = (1, 3)
        raw_logits = self.raw_bias[None].expand(roles[0].shape[0], -1).clone()
        for role_index, source_index in enumerate(raw_indices):
            raw_logits.add_(self.projected_series(roles[source_index], self.raw_weights[role_index]))
        topology_bands = []
        for role_index, source_index in enumerate(topology_indices):
            value = self.projected_series(roles[source_index], self.topology_weights[role_index])
            topology_bands.append(value + self.topology_bias[role_index][None])
        topology_bands = torch.stack(topology_bands, dim=1)
        topology_bands = torch.cat((topology_bands, torch.zeros_like(topology_bands[:, :1])), dim=1)
        return (raw_logits.float(), topology_bands.float())

def _candidate_forward_2a(model: nn.Module, values: torch.Tensor, raw_logits: torch.Tensor, topology_bands: torch.Tensor) -> dict[str, torch.Tensor]:
    anchor = model.core_routes.temporal_spectral.diagnostic_forward(values)
    evidence = model.core_routes.class_evidence_dynamics.diagnostic_forward(values)
    raw_phase = model.core_routes.temporally_indexed_morphology.diagnostic_forward(values)
    topology = model.topology_conditioned_morphology.diagnostic_forward_with_prefix(values, topology_bands)
    anchor_logits = anchor['final_logits']
    evidence_logits = evidence['sequence_logits']
    raw_phase_logits = raw_phase['sequence_logits']
    topology_phase_logits = topology['sequence_logits']
    neural = (anchor_logits + evidence_logits + raw_phase_logits + topology_phase_logits) / 4.0
    baseline = (1.0 - COVARIANCE_ALLOCATION) * neural + COVARIANCE_ALLOCATION * raw_logits
    residual = model.residual_from_features(anchor['features'], raw_phase['state_output'])
    fused = baseline + model.residual_weight * residual
    return {'final_logits': fused, 'base_logits': baseline, 'residual_logits': residual, 'temporal_spectral_logits': anchor_logits, 'class_evidence_dynamics_logits': evidence_logits, 'temporally_indexed_morphology_logits': raw_phase_logits, 'topology_conditioned_morphology_logits': topology_phase_logits, 'bandwise_covariance_logits': raw_logits, 'topology_band_logits': topology_bands}

def canonical(values: torch.Tensor, channels: int, samples: int) -> torch.Tensor:
    if values.ndim == 3:
        values = values.unsqueeze(1)
    if values.ndim != 4 or values.shape[1:] != (1, channels, samples):
        raise ValueError((tuple(values.shape), channels, samples))
    return values

def reordered_depth(branch, values: torch.Tensor, channels: int, samples: int) -> torch.Tensor:
    values = canonical(values, channels, samples)
    spatial_weight = branch.conv_depth.weight
    spatial = F.conv2d(values, spatial_weight, bias=None)
    temporal_weight = branch.temp_conv.weight.repeat_interleave(2, dim=0)
    temporal = F.conv2d(spatial, temporal_weight, bias=None, padding='same', groups=32)
    scale = branch.bn.weight * torch.rsqrt(branch.bn.running_var + branch.bn.eps)
    shift = branch.bn.bias - scale * branch.bn.running_mean
    scale = scale.repeat_interleave(2)[None, :, None, None]
    shift = shift.repeat_interleave(2)
    spatial_sum = spatial_weight.flatten(1).sum(1)
    return temporal * scale + (shift * spatial_sum)[None, :, None, None]

class _SelectedTemporalSpectralGateBinary:

    def __init__(self, branch, samples: int, channels: int, device: torch.device):
        dtype = torch.float32
        step = 250.0 / (2.0 * samples)
        lo, hi = (int(8.0 / step), int(30.0 / step))
        bins = torch.arange(lo, hi, dtype=dtype, device=device)
        omega = math.pi * bins / samples
        alpha = torch.cos(omega / 2.0)
        sample = torch.arange(samples, dtype=dtype, device=device)
        self.cosine = alpha[:, None] * torch.cos(omega[:, None] * (sample[None] + 0.5))
        self.sine = alpha[:, None] * torch.sin(omega[:, None] * (sample[None] + 0.5))
        self.kernel = branch.temp_conv.weight[:, 0, 0].detach().float()
        self.kernel_length = int(self.kernel.shape[-1])
        self.left_padding = (self.kernel_length - 1) // 2
        tap = torch.arange(self.kernel_length, dtype=dtype, device=device)
        phase = omega[:, None] * (self.left_padding - tap[None])
        self.response_cosine = torch.einsum('fr,kr->fk', self.kernel, torch.cos(phase))
        self.response_sine = -torch.einsum('fr,kr->fk', self.kernel, torch.sin(phase))
        self.outside_times = torch.tensor(list(range(-(self.kernel_length - 1 - self.left_padding), 0)) + list(range(samples, samples + self.left_padding)), dtype=torch.long, device=device)
        self.outside_basis = alpha[:, None] * torch.cos(omega[:, None] * (self.outside_times.float()[None] + 0.5))
        self.bn_scale = branch.bn.weight.detach().float() * torch.rsqrt(branch.bn.running_var.detach().float() + float(branch.bn.eps))
        self.bn_shift = branch.bn.bias.detach().float() - branch.bn.running_mean.detach().float() * self.bn_scale
        self.shift_response = self.cosine.sum(1)
        self.channels = channels
        self.samples = samples
        self.branch = branch

    def outside_outputs(self, values: torch.Tensor) -> torch.Tensor:
        raw = values[:, 0].float()
        outputs = []
        for outside_time in self.outside_times.tolist():
            value = torch.zeros((values.shape[0], self.kernel.shape[0], self.channels), dtype=torch.float32, device=values.device)
            for tap_index in range(self.kernel_length):
                input_index = outside_time + tap_index - self.left_padding
                if 0 <= input_index < self.samples:
                    value.add_(raw[:, None, :, input_index] * self.kernel[None, :, None, tap_index])
            outputs.append(value)
        return torch.stack(outputs, dim=-1)

    def gain(self, values: torch.Tensor) -> torch.Tensor:
        values = canonical(values, self.channels, self.samples)
        raw = values[:, 0].float()
        raw_cosine = torch.einsum('bcn,kn->bck', raw, self.cosine)
        raw_sine = torch.einsum('bcn,kn->bck', raw, self.sine)
        selected_full = torch.einsum('fk,bck->bfck', self.response_cosine, raw_cosine) + torch.einsum('fk,bck->bfck', self.response_sine, raw_sine)
        boundary = torch.einsum('ke,bfce->bfck', self.outside_basis, self.outside_outputs(values))
        selected = (selected_full - boundary) * self.bn_scale[None, :, None, None]
        selected.add_(self.bn_shift[None, :, None, None] * self.shift_response[None, None, None])
        summed = selected.sum(2)
        square_sum = selected.square().sum(2)
        adjacent = (selected[:, :, :-1] * selected[:, :, 1:]).sum(2)
        endpoints = selected[:, :, 0].square() + selected[:, :, -1].square()
        power = (summed.square() / (2.0 * self.channels) + square_sum / 4.0 + adjacent / 4.0 + endpoints / 8.0).mean(-1)
        gate = self.branch.spectral_gate
        return 2.0 * torch.sigmoid(gate.fc2(torch.relu(gate.fc1(power.to(gate.fc1.weight.dtype)))))

def parseval_roles(values: torch.Tensor, channels: int, samples: int, bands, graph, topology_all_bands=True) -> list[torch.Tensor]:
    raw = canonical(values, channels, samples)[:, 0].float()
    spectrum = torch.fft.rfft(raw, dim=-1)
    frequencies = torch.fft.rfftfreq(samples, d=1.0 / 250.0, device=raw.device)
    graph = graph.to(device=raw.device, dtype=raw.dtype)
    roles = []
    for band_index, (low, high) in enumerate(bands):
        keep = (frequencies >= low) & (frequencies < high)
        selected = spectrum[..., keep]
        covariance = (selected @ selected.conj().transpose(1, 2)).real * (2.0 / float(samples * samples))
        roles.append(covariance)
        if topology_all_bands or band_index < 2:
            roles.append(graph[None] @ covariance @ graph.t()[None])
    return roles

class _D31ConsumerProjectionBinary:

    def __init__(self, outer, channels: int, classes: int, device: torch.device):
        trunk = outer.trunk
        head = trunk.core_routes.bandwise_covariance.head
        weight = head.weight.detach().float()
        bias = head.bias.detach().float()
        features = channels * (channels + 1) // 2
        raw_mean = trunk.core_routes.bandwise_covariance.descriptor_mean.detach().float()
        raw_std = trunk.core_routes.bandwise_covariance.descriptor_std.detach().float().clamp_min(1e-06)
        topology_mean = trunk.topology_descriptor_mean[:2 * features].detach().float().view(2, features)
        topology_std = trunk.topology_descriptor_std[:2 * features].detach().float().clamp_min(1e-06).view(2, features)
        self.raw_weights = (weight / raw_std[None]).view(classes, 3, features).permute(1, 0, 2)
        self.raw_bias = bias - (weight * raw_mean[None] / raw_std[None]).sum(1)
        topology_head = weight.view(classes, 3, features)[:, :2]
        self.topology_weights = (topology_head / topology_std[None]).permute(1, 0, 2)
        self.topology_bias = bias[None] / 3.0 - (topology_head * topology_mean[None] / topology_std[None]).sum(2).transpose(0, 1)
        self.coefficients = chebyshev_coefficients(device)
        self.triangle = torch.triu_indices(channels, channels, device=device)
        self.offdiagonal = self.triangle[0] != self.triangle[1]
        self.identity = torch.eye(channels, device=device, dtype=torch.float32)

    def vector(self, matrix: torch.Tensor) -> torch.Tensor:
        vector = matrix[:, self.triangle[0], self.triangle[1]].clone()
        vector[:, self.offdiagonal] *= math.sqrt(2.0)
        return vector

    def projected(self, covariance: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        covariance = covariance.float()
        scale = covariance.diagonal(dim1=1, dim2=2).mean(1).clamp_min(1e-06)
        shrunk = 0.95 * covariance / scale[:, None, None] + 0.05 * self.identity[None]
        z = (2.0 * shrunk - (DOMAIN_LOW + DOMAIN_HIGH) * self.identity[None]) / (DOMAIN_HIGH - DOMAIN_LOW)
        previous = self.identity[None].expand_as(z)
        current = z
        output = self.coefficients[0] * F.linear(self.vector(previous), weight)
        output.add_(self.coefficients[1] * F.linear(self.vector(current), weight))
        for degree in range(2, DEGREE + 1):
            following = 2.0 * (z @ current) - previous
            output.add_(self.coefficients[degree] * F.linear(self.vector(following), weight))
            previous, current = (current, following)
        return output

    def apply(self, roles: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.raw_bias[None].expand(roles[0].shape[0], -1).clone()
        for index, source in enumerate((0, 2, 4)):
            raw.add_(self.projected(roles[source], self.raw_weights[index]))
        topology = []
        for index, source in enumerate((1, 3)):
            topology.append(self.projected(roles[source], self.topology_weights[index]) + self.topology_bias[index][None])
        topology = torch.stack(topology, dim=1)
        topology = torch.cat((topology, torch.zeros_like(topology[:, :1])), dim=1)
        return (raw, topology)

def route_weights(alpha: float, connectivity: float) -> dict[str, float]:
    neural = (1 - alpha) * (1 - connectivity) / 3 + alpha * 0.75 / 4
    return {'A': neural, 'E': neural, 'M': neural, 'T': alpha * 0.75 / 4, 'C': (1 - alpha) * connectivity + alpha * 0.25}

def _candidate_routes_binary(outer, values, raw_logits, topology_bands, weights, direction) -> dict[str, torch.Tensor]:
    trunk = outer.trunk
    anchor = trunk.core_routes.temporal_spectral.diagnostic_forward(values)
    evidence = trunk.core_routes.class_evidence_dynamics.diagnostic_forward(values)
    phase = trunk.core_routes.temporally_indexed_morphology.diagnostic_forward(values)
    topology = trunk.topology_conditioned_morphology.diagnostic_forward_with_prefix(values, topology_bands)
    anchor_features = anchor['features'].flatten(1)
    state = phase['state_output']
    mamba = torch.cat((state.mean(1), state.median(1).values, state[:, -1]), dim=1)
    reader = torch.cat((F.normalize(anchor_features, dim=1), F.normalize(mamba, dim=1)), dim=1)
    reader = reader.index_select(1, outer.readout_indices)
    residual = 0.75 * outer.residual_readout(reader) * direction.to(values.device)
    return {'A': weights['A'] * anchor['final_logits'], 'E': weights['E'] * evidence['sequence_logits'], 'M': weights['M'] * phase['sequence_logits'], 'T': weights['T'] * topology['sequence_logits'], 'C': weights['C'] * raw_logits, 'R': residual}

_DATASETS = {
    "2a": bcic2a, "bcic2a": bcic2a,
    "2b": bcic2b, "bcic2b": bcic2b,
    "openbmi": openbmi,
}


def _dataset(dataset):
    key = str(dataset).lower()
    try:
        module = _DATASETS[key]
    except KeyError:
        raise ValueError(f"unsupported TRACE dataset: {dataset!r}") from None
    return ("2a" if module is bcic2a else "2b" if module is bcic2b else "openbmi"), module


def _components_2a(payload):
    neural_weight = (1.0 - COVARIANCE_ALLOCATION) / 4.0
    return {
        "A": payload["temporal_spectral_logits"] * neural_weight,
        "E": payload["class_evidence_dynamics_logits"] * neural_weight,
        "M": payload["temporally_indexed_morphology_logits"] * neural_weight,
        "T": payload["topology_conditioned_morphology_logits"] * neural_weight,
        "C": payload["bandwise_covariance_logits"] * COVARIANCE_ALLOCATION,
        "R": payload["final_logits"] - payload["base_logits"],
        "final_logits": payload["final_logits"],
    }


def _reader_features(model, temporal_spectral, morphology):
    anchor_features = temporal_spectral["features"].flatten(1)
    state = morphology["state_output"]
    mamba = torch.cat((state.mean(1), state.median(1).values, state[:, -1]), dim=1)
    reader = torch.cat((F.normalize(anchor_features, dim=1), F.normalize(mamba, dim=1)), dim=1)
    return reader.index_select(1, model.readout_indices)


def _reference_binary(model, x, module, raw_descriptor, topology_descriptor):
    # Common A/M features have one owner, as in the paper's counted reference.
    trunk = model.trunk
    parent = trunk.core_routes
    anchor = parent.temporal_spectral.diagnostic_forward(x)
    evidence = parent.class_evidence_dynamics.diagnostic_forward(x)
    morphology = parent.temporally_indexed_morphology.diagnostic_forward(x)
    connectivity = parent.bandwise_covariance.forward_descriptor(raw_descriptor)
    _, topology_bands = trunk.topology_decomposition(topology_descriptor)
    topology = trunk.topology_conditioned_morphology.diagnostic_forward_with_prefix(x, topology_bands)
    reader = _reader_features(model, anchor, morphology)
    residual = model.residual_readout(reader) * module.DIR2.to(x.device)

    # Preserve the canonical wrapper's reference R = final - base subtraction.
    tri = (anchor["final_logits"] + evidence["sequence_logits"] + morphology["sequence_logits"]) / 3.0
    parent_fused = (1.0 - parent.covariance_allocation) * tri + parent.covariance_allocation * connectivity
    four_neural = (
        anchor["final_logits"] + evidence["sequence_logits"]
        + morphology["sequence_logits"] + topology["sequence_logits"]
    ) / 4.0
    four_fused = 0.75 * four_neural + 0.25 * connectivity
    base = (1.0 - module.TOPOLOGY_ALPHA) * parent_fused + module.TOPOLOGY_ALPHA * four_fused
    fused = base + 0.75 * residual
    weights = route_weights(float(module.TOPOLOGY_ALPHA), float(module.COVARIANCE_ALLOCATION))
    routes = {
        "A": weights["A"] * anchor["final_logits"],
        "E": weights["E"] * evidence["sequence_logits"],
        "M": weights["M"] * morphology["sequence_logits"],
        "T": weights["T"] * topology["sequence_logits"],
        "C": weights["C"] * connectivity,
        "R": fused - base,
    }
    routes["final_logits"] = sum(routes.values())
    return routes


@torch.inference_mode()
def reference_components(model, x, dataset):
    """Return six weighted original-graph routes and replay final_logits.

    Input is already normalized EEG [B,C,1000] or [B,1,C,1000].
    Binary A/M feature reuse is the reference counting convention; no weights
    are changed. Use a fresh, unprepared eval model for this graph.
    """
    key, module = _dataset(dataset)
    if model.training:
        raise ValueError("TRACE inference requires model.eval()")
    if hasattr(model, "_optimized_inference"):
        raise ValueError("reference_components requires an unprepared reference model")
    x = canonical(x, module.CHANNELS, module.SAMPLES)
    if key == "2a":
        raw, topology = module.joint_descriptors_single_evd(x)
        return _components_2a(model.diagnostic_forward(x, raw_descriptor=raw, topology_descriptor=topology))
    descriptors = module.joint_descriptors_2b if key == "2b" else module.joint_descriptors
    raw, topology = descriptors(x)
    return _reference_binary(model, x, module, raw, topology)


class _OptimizedInference:
    def __init__(self, model, dataset, module, device):
        self.model = model
        self.dataset = dataset
        self.module = module
        self.device = device
        trunk = model if dataset == "2a" else model.trunk
        anchor = trunk.core_routes.temporal_spectral
        gate_type = _SelectedTemporalSpectralGate2a if dataset == "2a" else _SelectedTemporalSpectralGateBinary
        self.gate = gate_type(anchor, module.SAMPLES, module.CHANNELS, device)
        self.projection = (
            _D31ConsumerProjection2a(model, device) if dataset == "2a"
            else _D31ConsumerProjectionBinary(model, module.CHANNELS, module.NUM_CLASSES, device)
        )
        for branch in (
            trunk.core_routes.class_evidence_dynamics,
            trunk.core_routes.temporally_indexed_morphology,
            trunk.topology_conditioned_morphology,
        ):
            def local_frontend(this, values, c=module.CHANNELS, n=module.SAMPLES):
                depth = reordered_depth(this, values, c, n)
                output = this.pool(this.act(this.bn_depth(depth)))
                if output.shape[1:] != (32, 1, 31):
                    raise RuntimeError(f"unexpected local grid {tuple(output.shape)}")
                return output
            branch.frontend_features = types.MethodType(local_frontend, branch)
        gate = self.gate

        def anchor_frontend(this, values, c=module.CHANNELS, n=module.SAMPLES):
            gain = gate.gain(canonical(values, c, n)).to(dtype=values.dtype)
            depth = reordered_depth(this, values, c, n)
            output = this.avgpool_depth(this.act_depth(this.bn_depth(depth)))
            output = this.incept_temp(output)
            output = this.avgpool_temp(this.act_temp(this.bn_temp(output)))
            if output.shape[1:] != (32, 1, 15):
                raise RuntimeError(f"unexpected temporal-spectral grid {tuple(output.shape)}")
            return output * gain[:, :, None, None]
        anchor.frontend_features = types.MethodType(anchor_frontend, anchor)

    @torch.inference_mode()
    def __call__(self, x):
        if self.model.training:
            raise ValueError("TRACE inference requires model.eval()")
        if x.device != self.device:
            raise ValueError("move EEG to the prepared model device before inference")
        module = self.module
        x = canonical(x, module.CHANNELS, module.SAMPLES)
        roles = parseval_roles(
            x, module.CHANNELS, module.SAMPLES, module.BANDS,
            module.GRAPH_HIGHPASS, topology_all_bands=self.dataset != "2a",
        )
        raw_logits, topology_bands = self.projection.apply(roles)
        if self.dataset == "2a":
            return _components_2a(_candidate_forward_2a(self.model, x, raw_logits, topology_bands))
        weights = route_weights(float(module.TOPOLOGY_ALPHA), float(module.COVARIANCE_ALLOCATION))
        routes = _candidate_routes_binary(self.model, x, raw_logits, topology_bands, weights, module.DIR2)
        routes["final_logits"] = sum(routes.values())
        return routes


@torch.inference_mode()
def prepare_optimized(model, dataset, device):
    """Precompute the validated gate/projections once on a loaded eval model.

    First call materialize_constraints(model) once, as in the validated replay.
    Forward-layer constraints remain enabled. This prepares the supplied model
    in place without registering tensors or changing state_dict keys. Load a
    separate model for the reference graph. Move to the final device and freeze
    parameters before calling; reload a fresh model after changing its weights.
    """
    key, module = _dataset(dataset)
    parameter = next(model.parameters())
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = parameter.device
    if model.training:
        raise ValueError("TRACE inference requires model.eval() before preparation")
    if parameter.device != device:
        raise ValueError("move the model to device before preparation")
    if parameter.dtype != torch.float32:
        raise ValueError("the validated TRACE inference graph uses float32 model weights")
    previous = getattr(model, "_optimized_inference", None)
    if previous is not None:
        if previous.dataset != key or previous.device != device:
            raise ValueError("load a fresh model before preparing a different dataset or device")
        return previous
    prepared = _OptimizedInference(model, key, module, device)
    object.__setattr__(model, "_optimized_inference", prepared)
    return prepared


@torch.inference_mode()
def optimized_scores(model, x, dataset):
    """Return weighted routes and final_logits, reusing one-time preparation.

    The explicit prepare_optimized API is preferred for profiling. Convenience
    first use materializes constraints once; later calls reuse prepared state.
    """
    prepared = getattr(model, "_optimized_inference", None)
    key, _ = _dataset(dataset)
    if prepared is None:
        materialize_constraints(model)
        prepared = prepare_optimized(model, key, x.device)
    if prepared.dataset != key:
        raise ValueError("the model was prepared for a different dataset")
    return prepared(x)


__all__ = [
    "ROUTES", "DEGREE", "DOMAIN_LOW", "DOMAIN_HIGH",
    "materialize_constraints", "prepare_optimized",
    "reference_components", "optimized_scores",
]
