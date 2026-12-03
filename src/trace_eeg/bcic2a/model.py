"""Self-contained 28,741-parameter TRACE model.

Input:  float EEG tensor [batch, 1, 22, 1000] (or [batch, 22, 1000])
Output: four-class logits [batch, 4]
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from ..compat import CheckpointCompatibleModule, legacy_attribute, legacy_keywords, paper_outputs
CHANNELS = 22
SAMPLES = 1000
NUM_CLASSES = 4
COVARIANCE_ALLOCATION = 0.25
RESIDUAL_SCALE = 0.75
BANDS = ((8.0, 13.0), (13.0, 20.0), (20.0, 30.0))
FEATURES_PER_BAND = CHANNELS * (CHANNELS + 1) // 2
LOGCOV_FEATURES = len(BANDS) * FEATURES_PER_BAND
READOUT_INPUT_DIM = 528
COMPACT_INPUT_DIM = 512
MASK_BYTES = READOUT_INPUT_DIM // 8
EXPECTED_PARAMETERS = 28741
TOPOLOGY_INIT_SEED = 2026081901

class Conv2dWithConstraint(nn.Conv2d):
    """EEGNet-style max-norm constrained convolution."""

    def __init__(self, *args, doWeightNorm=True, max_norm=1.0, **kwargs):
        self.max_norm = max_norm
        self.doWeightNorm = doWeightNorm
        super().__init__(*args, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.doWeightNorm:
            self.weight.data = torch.renorm(self.weight.data, p=2, dim=0, maxnorm=self.max_norm)
        return super().forward(x)

class LinearWithConstraint(nn.Linear):
    """EEGNet-style max-norm constrained linear layer."""

    def __init__(self, *args, doWeightNorm=True, max_norm=1.0, **kwargs):
        self.max_norm = max_norm
        self.doWeightNorm = doWeightNorm
        super().__init__(*args, **kwargs)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.doWeightNorm:
            self.weight.data = torch.renorm(self.weight.data, p=2, dim=0, maxnorm=self.max_norm)
        return super().forward(x)

class TemporalInception(CheckpointCompatibleModule):
    """Four-path temporal inception block used by the original EISATC code."""

    def __init__(self) -> None:
        super().__init__()
        common = dict(in_channels=32, out_channels=8, stride=1, padding='same', groups=8, bias=False, max_norm=0.5)
        self.conv1 = Conv2dWithConstraint(kernel_size=(1, 16), **common)
        self.conv2 = Conv2dWithConstraint(kernel_size=(1, 8), **common)
        self.conv3 = Conv2dWithConstraint(kernel_size=(1, 4), **common)
        self.pool4 = nn.MaxPool2d(kernel_size=(1, 3), stride=1, padding=(0, 1))
        self.conv4 = Conv2dWithConstraint(32, 8, kernel_size=1, stride=1, bias=False, max_norm=0.5)
        self.point_conv = Conv2dWithConstraint(32, 32, kernel_size=1, stride=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        merged = torch.cat((self.conv1(x), self.conv2(x), self.conv3(x), self.conv4(self.pool4(x))), dim=1)
        return self.point_conv(merged)

@dataclass(frozen=True)
class MambaConfig:
    d_model: int = 16
    d_state: int = 8
    expand: int = 2
    d_conv: int = 4

    @property
    def d_inner(self) -> int:
        return self.d_model * self.expand

class StateOnlyMambaCore(CheckpointCompatibleModule):
    """The width-16 selective state-space core used by TRACE.

    The deployed scan deliberately omits the direct D*u path; outputs are
    generated only through recurrent selective state.
    """

    def __init__(self) -> None:
        super().__init__()
        cfg = MambaConfig()
        self.cfg = cfg
        self.A_log = nn.Parameter(torch.log(torch.arange(1, cfg.d_state + 1)).repeat(cfg.d_inner, 1))
        self.D = nn.Parameter(torch.ones(cfg.d_inner))
        self.in_proj_2 = nn.Linear(cfg.d_model, cfg.d_inner * 3 + cfg.d_state * 2, bias=False)
        self.out_proj = nn.Linear(cfg.d_inner, cfg.d_model, bias=False)
        self.conv1d_2 = nn.Conv1d(cfg.d_inner + cfg.d_state * 2, cfg.d_inner + cfg.d_state * 2, kernel_size=cfg.d_conv, groups=cfg.d_inner + cfg.d_state * 2, padding=cfg.d_conv - 1, bias=True)

    @staticmethod
    def _selective_scan(u: torch.Tensor, delta: torch.Tensor, A: torch.Tensor, B: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
        delta_a = torch.exp(torch.einsum('bld,dn->bldn', delta, A))
        delta_b_u = torch.einsum('bld,bln,bld->bldn', delta, B, u)
        previous = torch.zeros_like(delta_b_u[:, 0])
        outputs = []
        for index in range(u.shape[1]):
            history = previous
            previous = delta_a[:, index] * history + delta_b_u[:, index]
            outputs.append(torch.einsum('bdn,bn->bd', previous, C[:, index]))
        return torch.stack(outputs, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        cfg = self.cfg
        projected = self.in_proj_2(x)
        delta, xbc, residual = projected.split((cfg.d_inner, cfg.d_inner + 2 * cfg.d_state, cfg.d_inner), dim=-1)
        xbc = self.conv1d_2(xbc.transpose(1, 2))[..., :length].transpose(1, 2)
        value, B, C = xbc.split((cfg.d_inner, cfg.d_state, cfg.d_state), dim=-1)
        value, B, C = (F.silu(value), F.silu(B), F.silu(C))
        A = -torch.exp(self.A_log.float())
        delta = F.softplus(delta)
        state = self._selective_scan(value, delta, A, B, C)
        return self.out_proj(state * F.silu(residual))

class StateOnlyMamba16(CheckpointCompatibleModule):
    """RMS-preserved state-only Mamba wrapper."""

    def __init__(self) -> None:
        super().__init__()
        self.core = StateOnlyMambaCore()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        state = self.core(x)
        input_rms = torch.sqrt(x.square().mean((1, 2), keepdim=True) + 1e-12)
        state_rms = torch.sqrt(state.square().mean((1, 2), keepdim=True) + 1e-12)
        return state * (input_rms / state_rms)

class LocalPatchFrontend(CheckpointCompatibleModule):
    """31-step local EEG tokenizer shared in shape, not in weights."""

    def __init__(self) -> None:
        super().__init__()
        self.temp_conv = Conv2dWithConstraint(1, 16, kernel_size=(1, 32), padding='same', bias=False, max_norm=0.5)
        self.bn = nn.BatchNorm2d(16)
        self.conv_depth = Conv2dWithConstraint(16, 32, kernel_size=(22, 1), groups=16, bias=False, max_norm=0.5)
        self.bn_depth = nn.BatchNorm2d(32)
        self.act = nn.ELU()
        self.pool = nn.AvgPool2d((1, 32), (1, 32))

    def frontend_features(self, x: torch.Tensor) -> torch.Tensor:
        x = _canonical_eeg(x)
        x = self.bn(self.temp_conv(x))
        x = self.pool(self.act(self.bn_depth(self.conv_depth(x))))
        if x.shape[1:] != (32, 1, 31):
            raise RuntimeError(f'unexpected local grid {tuple(x.shape)}')
        return x

class ClassEvidenceDynamicsRoute(LocalPatchFrontend):
    """Class-evidence and innovation trajectory branch."""

    def __init__(self) -> None:
        super().__init__()
        self.shallow_head = LinearWithConstraint(32 * 31, 4, max_norm=0.5, bias=False)
        self.state_input_norm = nn.LayerNorm(16)
        self.context_mamba = StateOnlyMamba16()
        self.state_summary_norm = nn.LayerNorm(32)
        self.state_head = LinearWithConstraint(32, 4, max_norm=0.5, bias=True)
        nn.init.zeros_(self.state_head.weight)
        nn.init.zeros_(self.state_head.bias)

    @paper_outputs
    def diagnostic_forward(self, x: torch.Tensor):
        features = self.frontend_features(x)
        tokens = features.squeeze(2).transpose(1, 2).contiguous()
        feature_major = tokens.transpose(1, 2).contiguous()
        shallow = self.shallow_head(features.flatten(1))
        weight = self.shallow_head.weight.view(4, 32, 31)
        class_evidence_dynamics = torch.einsum('bft,cft->btc', feature_major, weight)
        reconstruction = (class_evidence_dynamics.sum(1) - shallow).abs().max()
        centred = class_evidence_dynamics - class_evidence_dynamics.mean(2, keepdim=True)
        scale = torch.sqrt(centred.square().mean((1, 2), keepdim=True) + 1e-06)
        semantic = centred / scale
        delta = torch.cat((torch.zeros_like(semantic[:, :1]), torch.diff(semantic, dim=1)), dim=1)
        state_tokens = self.state_input_norm(torch.cat((semantic, delta, semantic.abs(), delta.abs()), dim=2))
        state_output = self.context_mamba(state_tokens)
        summary = torch.cat((state_output.mean(1), state_output[:, -1]), dim=1)
        deep = self.state_head(self.state_summary_norm(summary))
        return {'features': features, 'state_tokens': state_tokens, 'state_output': state_output, 'sequence_logits': deep, 'shallow_logits': shallow, 'reconstruction_error': reconstruction}

def sinusoidal_temporal_position(length=31, width=16) -> torch.Tensor:
    position = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    divisor = torch.exp(torch.arange(0, width, 2, dtype=torch.float32) * (-math.log(10000.0) / width))
    morphology = torch.zeros(length, width)
    morphology[:, 0::2] = torch.sin(position * divisor)
    morphology[:, 1::2] = torch.cos(position * divisor)
    return morphology

class TemporallyIndexedMorphologyRoute(LocalPatchFrontend):
    """Trial-centered local morphology and phase trajectory branch."""

    def __init__(self) -> None:
        super().__init__()
        self.state_input_norm = nn.LayerNorm(16)
        self.context_mamba = StateOnlyMamba16()
        self.state_summary_norm = nn.LayerNorm(32)
        self.state_head = LinearWithConstraint(32, 4, max_norm=0.5, bias=True)
        nn.init.zeros_(self.state_head.weight)
        nn.init.zeros_(self.state_head.bias)
        self.local_feature_projection = LinearWithConstraint(32, 16, max_norm=0.5, bias=False)
        self.register_buffer('temporal_position_code', sinusoidal_temporal_position(), persistent=True)

    def _tokens(self, x: torch.Tensor):
        features = self.frontend_features(x)
        tokens = features.squeeze(2).transpose(1, 2).contiguous()
        centred = tokens - tokens.mean(1, keepdim=True)
        scale = torch.sqrt(centred.square().mean(1, keepdim=True) + 1e-06)
        normalized = centred / scale
        projected = self.local_feature_projection(normalized)
        state_tokens = self.state_input_norm(projected + self.temporal_position_code)
        return (features, tokens, normalized, projected, state_tokens)

    def _readout(self, state_tokens: torch.Tensor):
        state_output = self.context_mamba(state_tokens)
        summary = torch.cat((state_output.mean(1), state_output[:, -1]), dim=1)
        return (self.state_head(self.state_summary_norm(summary)), state_output)

    @paper_outputs
    def diagnostic_forward(self, x: torch.Tensor):
        features, tokens, normalized, projected, state_tokens = self._tokens(x)
        deep, state_output = self._readout(state_tokens)
        return {'features': features, 'tokens': tokens, 'normalized_local_tokens': normalized, 'projected_local_tokens': projected, 'state_tokens': state_tokens, 'state_output': state_output, 'sequence_logits': deep, 'reconstruction_error': torch.zeros((), device=tokens.device)}

class TopologyConditionedMorphologyRoute(TemporallyIndexedMorphologyRoute):
    """Local morphology conditioned on covariance-derived topology tokens."""
    CONV_GAP = 3

    def semantic_prefix(self, band_logits: torch.Tensor) -> torch.Tensor:
        detached = band_logits.detach()
        centred = detached - detached.mean(-1, keepdim=True)
        scale = torch.sqrt(centred.square().mean(-1, keepdim=True) + 1e-06)
        semantic = centred / scale
        zeros = torch.zeros_like(semantic)
        raw = torch.cat((semantic, zeros, semantic.abs(), zeros), dim=-1)
        return self.state_input_norm(raw).detach()

    def _prefixed_readout(self, state_tokens, prefix):
        gap = torch.zeros(state_tokens.shape[0], self.CONV_GAP, state_tokens.shape[2], device=state_tokens.device, dtype=state_tokens.dtype)
        combined = torch.cat((prefix, gap, state_tokens), dim=1)
        raw_state = self.context_mamba.core(combined)
        local_state = raw_state[:, prefix.shape[1] + self.CONV_GAP:]
        input_rms = torch.sqrt(state_tokens.square().mean((1, 2), keepdim=True) + 1e-12)
        state_rms = torch.sqrt(local_state.square().mean((1, 2), keepdim=True) + 1e-12)
        state_output = local_state * (input_rms / state_rms)
        summary = torch.cat((state_output.mean(1), state_output[:, -1]), dim=1)
        return (self.state_head(self.state_summary_norm(summary)), state_output)

    @paper_outputs
    def diagnostic_forward_with_prefix(self, x: torch.Tensor, band_logits: torch.Tensor):
        features, tokens, normalized, projected, state_tokens = self._tokens(x)
        prefix = self.semantic_prefix(band_logits)
        deep, state_output = self._prefixed_readout(state_tokens, prefix)
        return {'features': features, 'tokens': tokens, 'normalized_local_tokens': normalized, 'projected_local_tokens': projected, 'state_tokens': state_tokens, 'prefix_token': prefix, 'state_output': state_output, 'sequence_logits': deep}

def _dct2(x: torch.Tensor) -> torch.Tensor:
    n_time = x.shape[-1]
    doubled_time = torch.cat((x, x.flip(-1)), dim=-1)
    time_dct = torch.fft.fft(doubled_time, dim=-1).real[..., :n_time] / 2.0
    n_space = x.shape[-2]
    doubled_space = torch.cat((time_dct, time_dct.flip(-2)), dim=-2)
    return torch.fft.fft(doubled_space, dim=-2).real[..., :n_space, :] / 2.0

class PostTokenSpectralGate(CheckpointCompatibleModule):

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(16, 2, bias=False)
        self.fc2 = nn.Linear(2, 32, bias=False)
        nn.init.zeros_(self.fc2.weight)

    def forward(self, fine_features: torch.Tensor) -> torch.Tensor:
        spectrum = _dct2(fine_features.float())
        step = 250.0 / (2.0 * fine_features.shape[-1])
        lo, hi = (int(8.0 / step), int(30.0 / step))
        power = spectrum[..., lo:hi].square().mean(-1).mean(-1)
        return 2.0 * torch.sigmoid(self.fc2(torch.relu(self.fc1(power))))
_ELECTRODE_COORDINATES = ((0.0, 3.0), (-3.0, 2.0), (-1.0, 2.0), (0.0, 2.0), (1.0, 2.0), (3.0, 2.0), (-5.0, 1.0), (-3.0, 1.0), (-1.0, 1.0), (0.0, 1.0), (1.0, 1.0), (3.0, 1.0), (5.0, 1.0), (-3.0, 0.0), (-1.0, 0.0), (0.0, 0.0), (1.0, 0.0), (3.0, 0.0), (-1.0, -1.0), (0.0, -1.0), (1.0, -1.0), (0.0, -2.0))

def _signed_topology_basis() -> torch.Tensor:
    coordinates = torch.tensor(_ELECTRODE_COORDINATES, dtype=torch.float32)
    centred = coordinates - coordinates.mean(0, keepdim=True)
    modes = centred.t().contiguous()
    return 0.5 * modes / modes.norm(dim=1, keepdim=True).clamp_min(1e-12)

class TemporalSpectralRoute(CheckpointCompatibleModule):
    """15-token anchor with post-token spectral gating."""

    def __init__(self) -> None:
        super().__init__()
        self.decision_logit = nn.Parameter(torch.zeros(()))
        self.logit_interaction_gate = nn.Parameter(torch.zeros(4))
        self.context_norm_gate = nn.Parameter(torch.zeros(32))
        self.topology_basis_gate = nn.Parameter(torch.zeros(32))
        self.register_buffer('physical_topology_basis', _signed_topology_basis())
        self.temp_conv = Conv2dWithConstraint(1, 16, kernel_size=(1, 32), padding='same', bias=False, max_norm=0.5)
        self.bn = nn.BatchNorm2d(16)
        self.conv_depth = Conv2dWithConstraint(16, 32, kernel_size=(22, 1), groups=16, bias=False, max_norm=0.5)
        self.bn_depth = nn.BatchNorm2d(32)
        self.act_depth = nn.ELU()
        self.avgpool_depth = nn.AvgPool2d((1, 8), (1, 8))
        self.incept_temp = TemporalInception()
        self.bn_temp = nn.BatchNorm2d(32)
        self.act_temp = nn.ELU()
        self.avgpool_temp = nn.AvgPool2d((1, 8), (1, 8))
        self.shallow_head = LinearWithConstraint(480, 4, max_norm=0.5, bias=False)
        self.deep_head = nn.Sequential(nn.LayerNorm(64), LinearWithConstraint(64, 4, max_norm=0.5, bias=False))
        self.logit_interaction = nn.Linear(8, 4)
        self.spectral_gate = PostTokenSpectralGate()

    def frontend_features(self, x: torch.Tensor) -> torch.Tensor:
        x = _canonical_eeg(x)
        fine = self.bn(self.temp_conv(x))
        gain = self.spectral_gate(fine).to(fine.dtype)
        x = self.conv_depth(fine)
        x = self.avgpool_depth(self.act_depth(self.bn_depth(x)))
        x = self.incept_temp(x)
        x = self.avgpool_temp(self.act_temp(self.bn_temp(x)))
        if x.shape[1:] != (32, 1, 15):
            raise RuntimeError(f'unexpected temporal-spectral grid {tuple(x.shape)}')
        return x * gain[:, :, None, None]

    @paper_outputs
    def diagnostic_forward(self, x: torch.Tensor):
        features = self.frontend_features(x)
        tokens = features.squeeze(2).transpose(1, 2).contiguous()
        feature_major = tokens.transpose(1, 2).contiguous()
        shallow = self.shallow_head(feature_major.flatten(1))
        deep = self.deep_head(torch.cat((tokens[:, -1], tokens[:, -1]), dim=1))
        weight = self.shallow_head.weight.view(4, 32, 15)
        class_evidence_dynamics = torch.einsum('bft,cft->btc', feature_major, weight)
        alpha = torch.sigmoid(self.decision_logit)
        interaction = torch.tanh(self.logit_interaction_gate) * self.logit_interaction(torch.cat((deep, shallow), dim=1))
        fused = alpha * shallow + (1.0 - alpha) * deep + interaction
        return {'features': features, 'tokens': tokens, 'shallow_logits': shallow, 'sequence_logits': deep, 'final_logits': fused, 'evidence': class_evidence_dynamics}

class BandwiseCovarianceHead(CheckpointCompatibleModule):

    def __init__(self, mean=None, std=None) -> None:
        super().__init__()
        self.register_buffer('descriptor_mean', torch.zeros(LOGCOV_FEATURES) if mean is None else torch.as_tensor(mean).float())
        self.register_buffer('descriptor_std', torch.ones(LOGCOV_FEATURES) if std is None else torch.as_tensor(std).float())
        rng_state = torch.random.get_rng_state()
        self.head = LinearWithConstraint(LOGCOV_FEATURES, 4, max_norm=0.5, bias=True)
        torch.random.set_rng_state(rng_state)

    def forward_descriptor(self, descriptor: torch.Tensor) -> torch.Tensor:
        normalized = (descriptor - self.descriptor_mean) / self.descriptor_std.clamp_min(1e-06)
        return self.head(normalized)

class CoreRoutes(CheckpointCompatibleModule):
    """Explicit container; no hidden parent-model inheritance."""

    def __init__(self, raw_mean=None, raw_std=None) -> None:
        super().__init__()
        self.temporal_spectral = TemporalSpectralRoute()
        self.class_evidence_dynamics = ClassEvidenceDynamicsRoute()
        self.temporally_indexed_morphology = TemporallyIndexedMorphologyRoute()
        self.bandwise_covariance = BandwiseCovarianceHead(raw_mean, raw_std)
_GRAPH_COORDINATES = np.asarray([(0, 3), (-2, 2), (-1, 2), (0, 2), (1, 2), (2, 2), (-3, 1), (-2, 1), (-1, 1), (0, 1), (1, 1), (2, 1), (3, 1), (-2, 0), (-1, 0), (0, 0), (1, 0), (2, 0), (-1, -1), (0, -1), (1, -1), (0, -2)], dtype=np.float32)

def _graph_highpass_matrix() -> torch.Tensor:
    distances = np.square(_GRAPH_COORDINATES[:, None] - _GRAPH_COORDINATES[None]).sum(-1)
    np.fill_diagonal(distances, np.inf)
    neighbours = np.argsort(distances, axis=1)[:, :4]
    matrix = np.eye(len(_GRAPH_COORDINATES), dtype=np.float32)
    for row, columns in enumerate(neighbours):
        matrix[row, columns] -= 0.25
    return torch.from_numpy(matrix)
GRAPH_HIGHPASS = _graph_highpass_matrix()

def _log_descriptor(covariance: torch.Tensor, triangle: torch.Tensor) -> torch.Tensor:
    mean_variance = covariance.diagonal(dim1=1, dim2=2).mean(1).clamp_min(1e-06)
    covariance = covariance / mean_variance[:, None, None]
    identity = torch.eye(covariance.shape[-1], device=covariance.device, dtype=covariance.dtype)
    covariance = 0.95 * covariance + 0.05 * identity[None]
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    logcov = eigenvectors @ torch.diag_embed(eigenvalues.clamp_min(1e-05).log()) @ eigenvectors.transpose(1, 2)
    vector = logcov[:, triangle[0], triangle[1]]
    vector[:, triangle[0] != triangle[1]] *= math.sqrt(2.0)
    return vector

@torch.no_grad()
def joint_descriptors_single_evd(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """One FFT path and one batched EVD for 3 raw + 2 topology bands."""
    values = _canonical_eeg(x)[:, 0].float()
    batch, channels, length = values.shape
    triangle = torch.triu_indices(channels, channels, device=values.device)
    graph = GRAPH_HIGHPASS.to(values.device, values.dtype)
    spectrum = torch.fft.rfft(values, dim=-1)
    frequencies = torch.fft.rfftfreq(length, d=1.0 / 250.0, device=values.device)
    covariances = []
    for band_index, (low, high) in enumerate(BANDS):
        masked = torch.zeros_like(spectrum)
        keep = (frequencies >= low) & (frequencies < high)
        masked[..., keep] = spectrum[..., keep]
        filtered = torch.fft.irfft(masked, n=length, dim=-1)
        filtered = filtered - filtered.mean(-1, keepdim=True)
        covariance = filtered @ filtered.transpose(1, 2) / length
        covariances.append(covariance)
        if band_index < 2:
            covariances.append(graph[None] @ covariance @ graph.t()[None])
    vectors = _log_descriptor(torch.cat(covariances), triangle)
    rows = vectors.split(batch, dim=0)
    raw = torch.cat((rows[0], rows[2], rows[4]), dim=1)
    topology = torch.cat((rows[1], rows[3]), dim=1)
    return (raw, topology)

def helmert_basis() -> torch.Tensor:
    return torch.tensor([[1 / math.sqrt(2), 1 / math.sqrt(6), 1 / math.sqrt(12)], [-1 / math.sqrt(2), 1 / math.sqrt(6), 1 / math.sqrt(12)], [0.0, -2 / math.sqrt(6), 1 / math.sqrt(12)], [0.0, 0.0, -3 / math.sqrt(12)]], dtype=torch.float32)

def _pack_indices(indices: torch.Tensor, *, device=None) -> torch.Tensor:
    device = indices.device if device is None else device
    indices = indices.to(device=device, dtype=torch.long)
    if indices.numel() != COMPACT_INPUT_DIM or indices.unique().numel() != COMPACT_INPUT_DIM:
        raise ValueError('readout mask must contain 512 unique indices')
    mask = torch.zeros(READOUT_INPUT_DIM, dtype=torch.uint8, device=device)
    mask[indices] = 1
    shifts = torch.arange(8, dtype=torch.int64, device=device)
    return (mask.view(MASK_BYTES, 8).long() << shifts).sum(1).to(torch.uint8)

def _unpack_indices(packed: torch.Tensor) -> torch.Tensor:
    shifts = torch.arange(8, dtype=torch.int64, device=packed.device)
    bits = (packed.long()[:, None] >> shifts & 1).reshape(-1)
    indices = bits.nonzero(as_tuple=False).flatten().long()
    if indices.numel() != COMPACT_INPUT_DIM:
        raise ValueError(f'packed mask selects {indices.numel()} columns')
    return indices

class TRACE(CheckpointCompatibleModule):
    """Self-contained TRACE classifier."""
    candidate = 'TRACE'

    def __init__(self, raw_mean=None, raw_std=None, topology_mean=None, topology_std=None, *, residual_weight: float=RESIDUAL_SCALE) -> None:
        super().__init__()
        self.core_routes = CoreRoutes(raw_mean, raw_std)
        cuda_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(TOPOLOGY_INIT_SEED)
            self.topology_conditioned_morphology = TopologyConditionedMorphologyRoute()
        self.register_buffer('topology_descriptor_mean', torch.zeros(LOGCOV_FEATURES) if topology_mean is None else torch.as_tensor(topology_mean).float())
        self.register_buffer('topology_descriptor_std', torch.ones(LOGCOV_FEATURES) if topology_std is None else torch.as_tensor(topology_std).float())
        with torch.random.fork_rng(devices=cuda_devices):
            self.residual_readout = nn.Linear(COMPACT_INPUT_DIM, 3, bias=False)
            nn.init.zeros_(self.residual_readout.weight)
        default = torch.arange(COMPACT_INPUT_DIM)
        self.register_buffer('readout_mask_packed', _pack_indices(default), persistent=True)
        self.register_buffer('readout_indices', default, persistent=False)
        self.register_buffer('readout_helmert', helmert_basis(), persistent=False)
        self.residual_weight = float(residual_weight)
        self.register_load_state_dict_post_hook(self._refresh_after_load)
        count = sum((parameter.numel() for parameter in self.parameters()))
        if count != EXPECTED_PARAMETERS:
            raise RuntimeError(f'parameter contract changed: {count} != {EXPECTED_PARAMETERS}')

    def _refresh_after_load(self, module, incompatible_keys):
        del module, incompatible_keys
        self.readout_indices = _unpack_indices(self.readout_mask_packed)

    def topology_decomposition(self, descriptor: torch.Tensor):
        expected = 2 * FEATURES_PER_BAND
        if descriptor.shape[-1] == LOGCOV_FEATURES:
            mean = self.topology_descriptor_mean
            std = self.topology_descriptor_std
            bands = 3
        elif descriptor.shape[-1] == expected:
            mean = self.topology_descriptor_mean[:expected]
            std = self.topology_descriptor_std[:expected]
            bands = 2
        else:
            raise ValueError(tuple(descriptor.shape))
        normalized = (descriptor - mean) / std.clamp_min(1e-06)
        head = self.core_routes.bandwise_covariance.head
        full_logits = head(normalized) if bands == 3 else None
        weights = head.weight.view(4, 3, FEATURES_PER_BAND)[:, :bands]
        band_descriptor = normalized.view(-1, bands, FEATURES_PER_BAND)
        band_logits = torch.einsum('bkd,ckd->bkc', band_descriptor, weights)
        if head.bias is not None:
            band_logits = band_logits + head.bias[None, None] / 3.0
        if bands == 2:
            band_logits = torch.cat((band_logits, torch.zeros_like(band_logits[:, :1])), 1)
        else:
            band_logits = band_logits.clone()
            band_logits[:, 2] = 0.0
        return (full_logits if full_logits is not None else band_logits.sum(1), band_logits)

    @staticmethod
    @legacy_keywords
    def readout_features(temporal_spectral_features, morphology_state):
        temporal_spectral = temporal_spectral_features.flatten(1)
        morphology = torch.cat((morphology_state.mean(1), morphology_state.median(1).values, morphology_state[:, -1]), dim=1)
        return torch.cat((F.normalize(temporal_spectral, dim=1), F.normalize(morphology, dim=1)), dim=1)

    @legacy_keywords
    def residual_from_features(self, temporal_spectral_features, morphology_state):
        features = self.readout_features(temporal_spectral_features, morphology_state)
        selected = features.index_select(1, self.readout_indices.to(features.device))
        return self.residual_readout(selected) @ self.readout_helmert.T

    @paper_outputs
    def diagnostic_forward(self, x: torch.Tensor, *, raw_descriptor: torch.Tensor, topology_descriptor: torch.Tensor):
        temporal_spectral = self.core_routes.temporal_spectral.diagnostic_forward(x)
        class_evidence_dynamics = self.core_routes.class_evidence_dynamics.diagnostic_forward(x)
        temporal_morphology = self.core_routes.temporally_indexed_morphology.diagnostic_forward(x)
        raw_logits = self.core_routes.bandwise_covariance.forward_descriptor(raw_descriptor)
        topology_logits, topology_bands = self.topology_decomposition(topology_descriptor)
        topology = self.topology_conditioned_morphology.diagnostic_forward_with_prefix(x, topology_bands)
        temporal_spectral_logits = temporal_spectral['final_logits']
        class_evidence_dynamics_logits = class_evidence_dynamics['sequence_logits']
        temporal_morphology_logits = temporal_morphology['sequence_logits']
        topology_morphology_logits = topology['sequence_logits']
        parent_neural = (temporal_spectral_logits + class_evidence_dynamics_logits + temporal_morphology_logits) / 3.0
        parent_fused = (1.0 - COVARIANCE_ALLOCATION) * parent_neural + COVARIANCE_ALLOCATION * raw_logits
        neural = (temporal_spectral_logits + class_evidence_dynamics_logits + temporal_morphology_logits + topology_morphology_logits) / 4.0
        baseline = (1.0 - COVARIANCE_ALLOCATION) * neural + COVARIANCE_ALLOCATION * raw_logits
        residual = self.residual_from_features(temporal_spectral['features'], temporal_morphology['state_output'])
        fused = baseline + self.residual_weight * residual
        return {'final_logits': fused, 'base_logits': baseline, 'residual_logits': residual, 'temporal_spectral_logits': temporal_spectral_logits, 'class_evidence_dynamics_logits': class_evidence_dynamics_logits, 'temporally_indexed_morphology_logits': temporal_morphology_logits, 'topology_conditioned_morphology_logits': topology_morphology_logits, 'bandwise_covariance_logits': raw_logits, 'topology_context_logits': topology_logits, 'topology_band_logits': topology_bands, 'temporal_spectral_features': temporal_spectral['features'], 'class_evidence_dynamics_state': class_evidence_dynamics['state_output'], 'temporally_indexed_morphology_state': temporal_morphology['state_output'], 'topology_conditioned_morphology_state': topology['state_output']}

    def forward(self, x: torch.Tensor, *, raw_descriptor: torch.Tensor, topology_descriptor: torch.Tensor) -> torch.Tensor:
        return self.diagnostic_forward(x, raw_descriptor=raw_descriptor, topology_descriptor=topology_descriptor)['final_logits']

    def forward_eeg(self, x: torch.Tensor) -> torch.Tensor:
        raw, topology = joint_descriptors_single_evd(x)
        return self(x, raw_descriptor=raw, topology_descriptor=topology)

def _canonical_eeg(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 3:
        x = x.unsqueeze(1)
    if x.ndim != 4 or tuple(x.shape[1:]) != (1, CHANNELS, SAMPLES):
        raise ValueError(f'expected [B,1,22,1000], got {tuple(x.shape)}')
    return x

@paper_outputs
def parameter_report(model: TRACE) -> dict[str, int]:
    report = {'temporal_spectral': sum((p.numel() for p in model.core_routes.temporal_spectral.parameters())), 'class_evidence_dynamics': sum((p.numel() for p in model.core_routes.class_evidence_dynamics.parameters())), 'temporally_indexed_morphology': sum((p.numel() for p in model.core_routes.temporally_indexed_morphology.parameters())), 'topology_conditioned_morphology': sum((p.numel() for p in model.topology_conditioned_morphology.parameters())), 'bandwise_covariance': sum((p.numel() for p in model.core_routes.bandwise_covariance.parameters())), 'residual_correction': sum((p.numel() for p in model.residual_readout.parameters()))}
    report['sequence_encoders'] = sum((p.numel() for branch in (model.core_routes.class_evidence_dynamics, model.core_routes.temporally_indexed_morphology, model.topology_conditioned_morphology) for p in branch.context_mamba.parameters()))
    report['total'] = sum((p.numel() for p in model.parameters()))
    return report
__all__ = ['TRACE', 'TemporalSpectralRoute', 'ClassEvidenceDynamicsRoute', 'TemporallyIndexedMorphologyRoute', 'TopologyConditionedMorphologyRoute', 'BandwiseCovarianceHead', 'CoreRoutes', 'joint_descriptors_single_evd', 'parameter_report', 'EXPECTED_PARAMETERS']

def __getattr__(name):
    return legacy_attribute(globals(), name)
