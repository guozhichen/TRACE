"""Three-channel BCI Competition IV 2b implementation of TRACE.

The trunk has 18,473 parameters. The compact binary readout adds 512
parameters for a deployed total of 18,985.
"""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F
from torch import nn
from ..compat import CheckpointCompatibleModule, legacy_attribute, legacy_keywords, paper_outputs
from ..bcic2a.model import TemporalSpectralRoute, BANDS, Conv2dWithConstraint, ClassEvidenceDynamicsRoute, LinearWithConstraint, TemporallyIndexedMorphologyRoute
CHANNELS = 3
SAMPLES = 1000
NUM_CLASSES = 2
TOKEN_DIM = 32
ANCHOR_TOKENS = 15
LOCAL_TOKENS = 31
STATE_DIM = 16
FEATURES_PER_BAND = CHANNELS * (CHANNELS + 1) // 2
LOGCOV_FEATURES = len(BANDS) * FEATURES_PER_BAND
TOPOLOGY_ALPHA = 2.0 / 3.0
TOPOLOGY_INIT_SEED = 2026081901
COVARIANCE_ALLOCATION = 0.25
READOUT_INPUT_DIM = 528
COMPACT_INPUT_DIM = 512
TRUNK_PARAMETERS = 18473
TOTAL_PARAMETERS = 18985
RMS_EPS = 1e-12
EPS = 1e-06
DIR2 = torch.tensor([1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0)])
GRAPH_HIGHPASS = torch.tensor([[1.0, -1.0, 0.0], [-0.5, 1.0, -0.5], [0.0, -1.0, 1.0]], dtype=torch.float32)

def _canonical_2b(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 3:
        x = x.unsqueeze(1)
    if x.ndim != 4 or x.shape[1:] != (1, CHANNELS, SAMPLES):
        raise ValueError(f'expected [B,1,3,1000], got {tuple(x.shape)}')
    return x

def _three_channel_depthwise() -> nn.Module:
    return Conv2dWithConstraint(16, TOKEN_DIM, kernel_size=(CHANNELS, 1), groups=16, bias=False, max_norm=0.5)

class BCIC2bTemporalSpectralRoute(TemporalSpectralRoute):

    def __init__(self) -> None:
        super().__init__()
        self.conv_depth = _three_channel_depthwise()
        self.shallow_head = LinearWithConstraint(TOKEN_DIM * ANCHOR_TOKENS, NUM_CLASSES, max_norm=0.5, bias=False)
        self.deep_head = nn.Sequential(nn.LayerNorm(2 * TOKEN_DIM), LinearWithConstraint(2 * TOKEN_DIM, NUM_CLASSES, max_norm=0.5, bias=False))
        self.logit_interaction = nn.Linear(2 * NUM_CLASSES, NUM_CLASSES)
        self.logit_interaction_gate = nn.Parameter(torch.zeros(NUM_CLASSES))

    def frontend_features(self, x: torch.Tensor) -> torch.Tensor:
        x = _canonical_2b(x)
        fine = self.bn(self.temp_conv(x))
        gain = self.spectral_gate(fine).to(dtype=fine.dtype)
        values = self.conv_depth(fine)
        values = self.avgpool_depth(self.act_depth(self.bn_depth(values)))
        values = self.incept_temp(values)
        values = self.avgpool_temp(self.act_temp(self.bn_temp(values)))
        if values.shape[1:] != (TOKEN_DIM, 1, ANCHOR_TOKENS):
            raise RuntimeError(f'unexpected temporal-spectral grid {tuple(values.shape)}')
        return values * gain[:, :, None, None]

    @paper_outputs
    def diagnostic_forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.frontend_features(x)
        tokens = features.squeeze(2).transpose(1, 2).contiguous()
        feature_major = tokens.transpose(1, 2).contiguous()
        shallow = self.shallow_head(feature_major.flatten(1))
        deep = self.deep_head(torch.cat((tokens[:, -1], tokens[:, -1]), dim=1))
        weight = self.shallow_head.weight.view(NUM_CLASSES, TOKEN_DIM, ANCHOR_TOKENS)
        class_evidence_dynamics = torch.einsum('bft,cft->btc', feature_major, weight)
        reconstruction = (class_evidence_dynamics.sum(1) - shallow).abs().max()
        alpha = torch.sigmoid(self.decision_logit)
        interaction = torch.tanh(self.logit_interaction_gate) * self.logit_interaction(torch.cat((deep, shallow), dim=1))
        fused = alpha * shallow + (1.0 - alpha) * deep + interaction
        return {'features': features, 'tokens': tokens, 'shallow_logits': shallow, 'sequence_logits': deep, 'final_logits': fused, 'evidence': class_evidence_dynamics, 'reconstruction_error': reconstruction}

class _BCIC2bLocalMixin:

    def frontend_features(self, x: torch.Tensor) -> torch.Tensor:
        values = _canonical_2b(x)
        values = self.bn(self.temp_conv(values))
        values = self.pool(self.act(self.bn_depth(self.conv_depth(values))))
        if values.shape[1:] != (TOKEN_DIM, 1, LOCAL_TOKENS):
            raise RuntimeError(f'unexpected local grid {tuple(values.shape)}')
        return values

class BCIC2bClassEvidenceDynamicsRoute(_BCIC2bLocalMixin, ClassEvidenceDynamicsRoute):

    def __init__(self) -> None:
        super().__init__()
        self.conv_depth = _three_channel_depthwise()
        self.shallow_head = LinearWithConstraint(TOKEN_DIM * LOCAL_TOKENS, NUM_CLASSES, max_norm=0.5, bias=False)
        self.state_head = LinearWithConstraint(2 * STATE_DIM, NUM_CLASSES, max_norm=0.5, bias=True)
        nn.init.zeros_(self.state_head.weight)
        nn.init.zeros_(self.state_head.bias)

    @paper_outputs
    def diagnostic_forward(self, x: torch.Tensor):
        features = self.frontend_features(x)
        tokens = features.squeeze(2).transpose(1, 2).contiguous()
        feature_major = tokens.transpose(1, 2).contiguous()
        shallow = self.shallow_head(features.flatten(1))
        weight = self.shallow_head.weight.view(NUM_CLASSES, TOKEN_DIM, LOCAL_TOKENS)
        class_evidence_dynamics = torch.einsum('bft,cft->btc', feature_major, weight)
        reconstruction = (class_evidence_dynamics.sum(1) - shallow).abs().max()
        centred = class_evidence_dynamics - class_evidence_dynamics.mean(2, keepdim=True)
        scale = torch.sqrt(centred.square().mean((1, 2), keepdim=True) + EPS)
        binary = centred / scale
        semantic = torch.cat((binary, -binary), dim=2)
        delta = torch.cat((torch.zeros_like(semantic[:, :1]), torch.diff(semantic, dim=1)), dim=1)
        state_tokens = self.state_input_norm(torch.cat((semantic, delta, semantic.abs(), delta.abs()), dim=2))
        state_output = self.context_mamba(state_tokens)
        summary = torch.cat((state_output.mean(1), state_output[:, -1]), dim=1)
        deep = self.state_head(self.state_summary_norm(summary))
        return {'features': features, 'tokens': tokens, 'shallow_logits': shallow, 'sequence_logits': deep, 'state_tokens': state_tokens, 'state_output': state_output, 'reconstruction_error': reconstruction}

class BCIC2bTemporallyIndexedMorphologyRoute(_BCIC2bLocalMixin, TemporallyIndexedMorphologyRoute):

    def __init__(self) -> None:
        super().__init__()
        self.conv_depth = _three_channel_depthwise()
        self.state_head = LinearWithConstraint(2 * STATE_DIM, NUM_CLASSES, max_norm=0.5, bias=True)
        nn.init.zeros_(self.state_head.weight)
        nn.init.zeros_(self.state_head.bias)

    def _tokens(self, x: torch.Tensor):
        features = self.frontend_features(x)
        tokens = features.squeeze(2).transpose(1, 2).contiguous()
        centred = tokens - tokens.mean(1, keepdim=True)
        scale = torch.sqrt(centred.square().mean(1, keepdim=True) + EPS)
        normalized = centred / scale
        projected = self.local_feature_projection(normalized)
        state_tokens = self.state_input_norm(projected + self.temporal_position_code)
        return (features, tokens, normalized, projected, state_tokens)

    @paper_outputs
    def diagnostic_forward(self, x: torch.Tensor):
        features, tokens, normalized, projected, state_tokens = self._tokens(x)
        deep, state_output = self._readout(state_tokens)
        return {'features': features, 'tokens': tokens, 'normalized_local_tokens': normalized, 'projected_local_tokens': projected, 'state_tokens': state_tokens, 'state_output': state_output, 'sequence_logits': deep}

@torch.no_grad()
def logcov_descriptors(x: torch.Tensor, batch_size: int=128) -> torch.Tensor:
    values = _canonical_2b(x)[:, 0]
    device = values.device
    triangle = torch.triu_indices(CHANNELS, CHANNELS, device=device)
    rows = []
    for start in range(0, len(values), batch_size):
        batch = values[start:start + batch_size].float()
        spectrum = torch.fft.rfft(batch, dim=-1)
        frequencies = torch.fft.rfftfreq(batch.shape[-1], d=1.0 / 250.0, device=device)
        band_rows = []
        for low, high in BANDS:
            masked = torch.zeros_like(spectrum)
            keep = (frequencies >= low) & (frequencies < high)
            masked[..., keep] = spectrum[..., keep]
            filtered = torch.fft.irfft(masked, n=batch.shape[-1], dim=-1)
            filtered = filtered - filtered.mean(-1, keepdim=True)
            covariance = filtered @ filtered.transpose(1, 2) / filtered.shape[-1]
            mean_variance = covariance.diagonal(dim1=1, dim2=2).mean(1).clamp_min(1e-06)
            covariance = covariance / mean_variance[:, None, None]
            covariance = 0.95 * covariance + 0.05 * torch.eye(CHANNELS, device=device)[None]
            eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
            logcov = eigenvectors @ torch.diag_embed(eigenvalues.clamp_min(1e-05).log()) @ eigenvectors.transpose(1, 2)
            vector = logcov[:, triangle[0], triangle[1]]
            vector[:, triangle[0] != triangle[1]] *= math.sqrt(2.0)
            band_rows.append(vector)
        rows.append(torch.cat(band_rows, dim=1))
    return torch.cat(rows)

@torch.no_grad()
def topology_logcov_descriptors(x: torch.Tensor) -> torch.Tensor:
    values = _canonical_2b(x)[:, 0]
    graph = GRAPH_HIGHPASS.to(device=values.device, dtype=values.dtype)
    transformed = torch.einsum('ij,bjt->bit', graph, values)
    return logcov_descriptors(transformed[:, None])

@torch.no_grad()
def joint_descriptors_2b(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return (logcov_descriptors(x), topology_logcov_descriptors(x))

class BCIC2bBandwiseCovarianceHead(CheckpointCompatibleModule):

    def __init__(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer('descriptor_mean', mean.float().clone())
        self.register_buffer('descriptor_std', std.float().clone())
        self.head = LinearWithConstraint(LOGCOV_FEATURES, NUM_CLASSES, max_norm=0.5, bias=True)

    def forward_descriptor(self, descriptor: torch.Tensor) -> torch.Tensor:
        values = (descriptor - self.descriptor_mean) / self.descriptor_std.clamp_min(1e-06)
        return self.head(values)

class BCIC2bCoreRoutes(CheckpointCompatibleModule):

    def __init__(self, raw_mean: torch.Tensor, raw_std: torch.Tensor) -> None:
        super().__init__()
        self.temporal_spectral = BCIC2bTemporalSpectralRoute()
        self.class_evidence_dynamics = BCIC2bClassEvidenceDynamicsRoute()
        self.temporally_indexed_morphology = BCIC2bTemporallyIndexedMorphologyRoute()
        self.bandwise_covariance = BCIC2bBandwiseCovarianceHead(raw_mean, raw_std)
        self.covariance_allocation = COVARIANCE_ALLOCATION

    @paper_outputs
    def diagnostic_forward(self, x, descriptor):
        temporal_spectral = self.temporal_spectral.diagnostic_forward(x)
        class_evidence_dynamics = self.class_evidence_dynamics.diagnostic_forward(x)
        morphology = self.temporally_indexed_morphology.diagnostic_forward(x)
        tri = (temporal_spectral['final_logits'] + class_evidence_dynamics['sequence_logits'] + morphology['sequence_logits']) / 3.0
        covariance_logits = self.bandwise_covariance.forward_descriptor(descriptor)
        fused = (1.0 - self.covariance_allocation) * tri + self.covariance_allocation * covariance_logits
        return {'temporal_spectral_logits': temporal_spectral['final_logits'], 'class_evidence_dynamics_logits': class_evidence_dynamics['sequence_logits'], 'temporally_indexed_morphology_logits': morphology['sequence_logits'], 'three_route_logits': tri, 'bandwise_covariance_logits': covariance_logits, 'final_logits': fused, 'class_evidence_dynamics_tokens': class_evidence_dynamics['state_tokens'], 'temporally_indexed_morphology_tokens': morphology['state_tokens'], 'class_evidence_dynamics_state': class_evidence_dynamics['state_output'], 'temporally_indexed_morphology_state': morphology['state_output']}

    def forward(self, x, descriptor):
        return self.diagnostic_forward(x, descriptor)['final_logits']

class BCIC2bTopologyConditionedMorphologyRoute(BCIC2bTemporallyIndexedMorphologyRoute):
    CONV_GAP = 3

    def semantic_prefix(self, band_logits: torch.Tensor) -> torch.Tensor:
        detached = band_logits.detach()
        centred = detached - detached.mean(dim=-1, keepdim=True)
        scale = torch.sqrt(centred.square().mean(dim=-1, keepdim=True) + EPS)
        binary = centred / scale
        semantic = torch.cat((binary, -binary), dim=-1)
        zeros = torch.zeros_like(semantic)
        raw = torch.cat((semantic, zeros, semantic.abs(), zeros), dim=-1)
        return self.state_input_norm(raw).detach()

    def run_prefixed_state(self, state_tokens, prefix_token):
        gap = torch.zeros(state_tokens.shape[0], self.CONV_GAP, state_tokens.shape[2], device=state_tokens.device, dtype=state_tokens.dtype)
        combined = torch.cat((prefix_token, gap, state_tokens), dim=1)
        raw_state = self.context_mamba.core(combined)
        local_state = raw_state[:, prefix_token.shape[1] + self.CONV_GAP:]
        input_rms = torch.sqrt(state_tokens.square().mean((1, 2), keepdim=True) + RMS_EPS)
        state_rms = torch.sqrt(local_state.square().mean((1, 2), keepdim=True) + RMS_EPS)
        return local_state * (input_rms / state_rms)

    def logits_from_tokens(self, state_tokens, prefix_token):
        state_output = self.run_prefixed_state(state_tokens, prefix_token)
        summary = torch.cat((state_output.mean(1), state_output[:, -1]), dim=1)
        return (self.state_head(self.state_summary_norm(summary)), state_output)

    @paper_outputs
    def diagnostic_forward_with_prefix(self, x, band_logits):
        features, tokens, normalized, projected, state_tokens = self._tokens(x)
        prefix = self.semantic_prefix(band_logits)
        deep, state_output = self.logits_from_tokens(state_tokens, prefix)
        return {'features': features, 'tokens': tokens, 'normalized_local_tokens': normalized, 'projected_local_tokens': projected, 'state_tokens': state_tokens, 'prefix_token': prefix, 'state_output': state_output, 'sequence_logits': deep}

class TRACE2bTrunk(CheckpointCompatibleModule):
    candidate = 'TRACE_BCIC2B_TRUNK'

    def __init__(self, raw_mean, raw_std, topology_mean, topology_std):
        super().__init__()
        self.core_routes = BCIC2bCoreRoutes(raw_mean, raw_std)
        devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(TOPOLOGY_INIT_SEED)
            self.topology_conditioned_morphology = BCIC2bTopologyConditionedMorphologyRoute()
        self.register_buffer('topology_descriptor_mean', topology_mean.float().clone())
        self.register_buffer('topology_descriptor_std', topology_std.float().clone())
        count = sum((parameter.numel() for parameter in self.parameters()))
        if count != TRUNK_PARAMETERS:
            raise RuntimeError(f'2b trunk parameter mismatch: {count} != {TRUNK_PARAMETERS}')

    def topology_decomposition(self, descriptor):
        normalized = (descriptor - self.topology_descriptor_mean) / self.topology_descriptor_std.clamp_min(1e-06)
        head = self.core_routes.bandwise_covariance.head
        logits = head(normalized)
        weights = head.weight.view(NUM_CLASSES, len(BANDS), FEATURES_PER_BAND)
        band_descriptor = normalized.view(-1, len(BANDS), FEATURES_PER_BAND)
        band_logits = torch.einsum('bkd,ckd->bkc', band_descriptor, weights)
        if head.bias is not None:
            band_logits = band_logits + head.bias[None, None] / len(BANDS)
        band_logits = band_logits.clone()
        band_logits[:, 2] = 0.0
        return (logits, band_logits)

    @paper_outputs
    def diagnostic_forward(self, x, raw_descriptor, topology_descriptor):
        parent = self.core_routes.diagnostic_forward(x, raw_descriptor)
        topology_logits, topology_bands = self.topology_decomposition(topology_descriptor)
        topology = self.topology_conditioned_morphology.diagnostic_forward_with_prefix(x, topology_bands)
        parent_fused = parent['final_logits']
        four_neural = (parent['temporal_spectral_logits'] + parent['class_evidence_dynamics_logits'] + parent['temporally_indexed_morphology_logits'] + topology['sequence_logits']) / 4.0
        four_fused = 0.75 * four_neural + 0.25 * parent['bandwise_covariance_logits']
        fused = (1.0 - TOPOLOGY_ALPHA) * parent_fused + TOPOLOGY_ALPHA * four_fused
        return {'final_logits': fused, 'three_route_fused_logits': parent_fused, 'three_route_logits': parent['three_route_logits'], 'temporal_spectral_logits': parent['temporal_spectral_logits'], 'class_evidence_dynamics_logits': parent['class_evidence_dynamics_logits'], 'temporally_indexed_morphology_logits': parent['temporally_indexed_morphology_logits'], 'topology_conditioned_morphology_logits': topology['sequence_logits'], 'bandwise_covariance_logits': parent['bandwise_covariance_logits'], 'topology_context_logits': topology_logits, 'topology_band_logits': topology_bands, 'topology_conditioned_morphology_tokens': topology['state_tokens'], 'topology_context_tokens': topology['prefix_token'], 'topology_conditioned_morphology_state': topology['state_output']}

    def forward(self, x, raw_descriptor, topology_descriptor):
        return self.diagnostic_forward(x, raw_descriptor, topology_descriptor)['final_logits']

class TRACE2b(CheckpointCompatibleModule):
    candidate = 'TRACE_BCIC2B'

    @legacy_keywords
    def __init__(self, trunk: TRACE2bTrunk, residual_weight, keep):
        super().__init__()
        self.trunk = trunk
        self.residual_readout = nn.Linear(COMPACT_INPUT_DIM, 1, bias=False)
        self.residual_readout.weight.data.copy_(residual_weight)
        self.register_buffer('readout_indices', keep.clone().long())
        count = sum((parameter.numel() for parameter in self.parameters()))
        if count != TOTAL_PARAMETERS:
            raise RuntimeError(f'2b residual model parameter mismatch: {count} != {TOTAL_PARAMETERS}')

    def reader_features(self, x, raw_descriptor):
        parent = self.trunk.core_routes.diagnostic_forward(x, raw_descriptor)
        temporal_spectral = self.trunk.core_routes.temporal_spectral.frontend_features(x).flatten(1)
        state = parent['temporally_indexed_morphology_state']
        mamba = torch.cat((state.mean(1), state.median(1).values, state[:, -1]), dim=1)
        full = torch.cat((F.normalize(temporal_spectral, dim=1), F.normalize(mamba, dim=1)), dim=1)
        return full.index_select(1, self.readout_indices)

    @paper_outputs
    def diagnostic_forward(self, x, raw_descriptor, topology_descriptor):
        payload = self.trunk.diagnostic_forward(x, raw_descriptor, topology_descriptor)
        residual = self.residual_readout(self.reader_features(x, raw_descriptor)) * DIR2.to(x.device)
        result = dict(payload)
        result['base_logits'] = payload['final_logits']
        result['residual_logits'] = residual
        result['final_logits'] = payload['final_logits'] + 0.75 * residual
        return result

    def forward(self, x, raw_descriptor, topology_descriptor):
        return self.diagnostic_forward(x, raw_descriptor, topology_descriptor)['final_logits']

@paper_outputs
def parameter_report_2b(model: nn.Module) -> dict[str, int]:
    report = {'total': sum((p.numel() for p in model.parameters())), 'sequence_encoders': sum((p.numel() for name, p in model.named_parameters() if 'context_mamba' in name))}
    if isinstance(model, TRACE2b):
        report.update({'trunk': TRUNK_PARAMETERS, 'residual_correction': COMPACT_INPUT_DIM})
    return report
__all__ = ['TRACE2bTrunk', 'COMPACT_INPUT_DIM', 'DIR2', 'LOGCOV_FEATURES', 'READOUT_INPUT_DIM', 'TOTAL_PARAMETERS', 'TRUNK_PARAMETERS', 'TRACE2b', 'joint_descriptors_2b', 'logcov_descriptors', 'parameter_report_2b', 'topology_logcov_descriptors']

def __getattr__(name):
    return legacy_attribute(globals(), name)
