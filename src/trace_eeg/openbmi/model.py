"""Twenty-channel binary TRACE implementation for OpenBMI.

The sensor height, montage graph, covariance descriptor width, and class
endpoints are adapted to OpenBMI while preserving the five TRACE routes.
"""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F
from torch import nn
from ..compat import CheckpointCompatibleModule, legacy_attribute, legacy_keywords, paper_outputs
from ..bcic2b.model import BCIC2bTemporalSpectralRoute, BCIC2bClassEvidenceDynamicsRoute, BCIC2bTemporallyIndexedMorphologyRoute, BCIC2bTopologyConditionedMorphologyRoute, COMPACT_INPUT_DIM, DIR2, READOUT_INPUT_DIM
from ..bcic2a.model import BANDS, Conv2dWithConstraint, LinearWithConstraint
from ..constants import OPENBMI_CHANNELS as CHANNEL_NAMES, OPENBMI_NUM_CHANNELS as NUM_CHANNELS, TOPOLOGY_INIT_SEED, WINDOW_SAMPLES
CHANNELS = NUM_CHANNELS
SAMPLES = WINDOW_SAMPLES
NUM_CLASSES = 2
TOKEN_DIM = 32
STATE_DIM = 16
FEATURES_PER_BAND = CHANNELS * (CHANNELS + 1) // 2
LOGCOV_FEATURES = len(BANDS) * FEATURES_PER_BAND
TRUNK_PARAMETERS = 21873
TOTAL_PARAMETERS = 22385
TOPOLOGY_ALPHA = 2.0 / 3.0
COVARIANCE_ALLOCATION = 0.25
RMS_EPS = 1e-12
EPS = 1e-06

def _canonical(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 3:
        x = x.unsqueeze(1)
    if x.ndim != 4 or x.shape[1:] != (1, CHANNELS, SAMPLES):
        raise ValueError(f'expected [B,1,{CHANNELS},{SAMPLES}], got {tuple(x.shape)}')
    return x

def _spatial_depthwise() -> nn.Module:
    return Conv2dWithConstraint(16, TOKEN_DIM, kernel_size=(CHANNELS, 1), groups=16, bias=False, max_norm=0.5)

def _montage_graph() -> torch.Tensor:
    positions = {'FC5': (-3.0, 1.0), 'FC3': (-2.0, 1.0), 'FC1': (-1.0, 1.0), 'FC2': (1.0, 1.0), 'FC4': (2.0, 1.0), 'FC6': (3.0, 1.0), 'C5': (-3.0, 0.0), 'C3': (-2.0, 0.0), 'C1': (-1.0, 0.0), 'Cz': (0.0, 0.0), 'C2': (1.0, 0.0), 'C4': (2.0, 0.0), 'C6': (3.0, 0.0), 'CP5': (-3.0, -1.0), 'CP3': (-2.0, -1.0), 'CP1': (-1.0, -1.0), 'CPz': (0.0, -1.0), 'CP2': (1.0, -1.0), 'CP4': (2.0, -1.0), 'CP6': (3.0, -1.0)}
    coordinate = torch.tensor([positions[name] for name in CHANNEL_NAMES])
    distance = torch.cdist(coordinate, coordinate)
    graph = torch.eye(CHANNELS)
    for row in range(CHANNELS):
        neighbours = torch.argsort(distance[row])[1:5]
        graph[row, neighbours] = -0.25
    return graph
GRAPH_HIGHPASS = _montage_graph()

class OpenBMITemporalSpectralRoute(BCIC2bTemporalSpectralRoute):

    def __init__(self) -> None:
        super().__init__()
        self.conv_depth = _spatial_depthwise()

    def frontend_features(self, x: torch.Tensor) -> torch.Tensor:
        x = _canonical(x)
        fine = self.bn(self.temp_conv(x))
        gain = self.spectral_gate(fine).to(dtype=fine.dtype)
        values = self.conv_depth(fine)
        values = self.avgpool_depth(self.act_depth(self.bn_depth(values)))
        values = self.incept_temp(values)
        values = self.avgpool_temp(self.act_temp(self.bn_temp(values)))
        if values.shape[1:] != (TOKEN_DIM, 1, 15):
            raise RuntimeError(f'unexpected temporal-spectral grid {tuple(values.shape)}')
        return values * gain[:, :, None, None]

class _OpenBMILocalMixin:

    def frontend_features(self, x: torch.Tensor) -> torch.Tensor:
        values = _canonical(x)
        values = self.bn(self.temp_conv(values))
        values = self.pool(self.act(self.bn_depth(self.conv_depth(values))))
        if values.shape[1:] != (TOKEN_DIM, 1, 31):
            raise RuntimeError(f'unexpected local grid {tuple(values.shape)}')
        return values

class OpenBMIClassEvidenceDynamicsRoute(_OpenBMILocalMixin, BCIC2bClassEvidenceDynamicsRoute):

    def __init__(self) -> None:
        super().__init__()
        self.conv_depth = _spatial_depthwise()

class OpenBMITemporallyIndexedMorphologyRoute(_OpenBMILocalMixin, BCIC2bTemporallyIndexedMorphologyRoute):

    def __init__(self) -> None:
        super().__init__()
        self.conv_depth = _spatial_depthwise()

@torch.no_grad()
def _log_descriptor(covariance: torch.Tensor, triangle: torch.Tensor) -> torch.Tensor:
    mean_variance = covariance.diagonal(dim1=1, dim2=2).mean(1).clamp_min(1e-06)
    covariance = covariance / mean_variance[:, None, None]
    identity = torch.eye(CHANNELS, device=covariance.device, dtype=covariance.dtype)
    covariance = 0.95 * covariance + 0.05 * identity[None]
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    logcov = eigenvectors @ torch.diag_embed(eigenvalues.clamp_min(1e-05).log()) @ eigenvectors.transpose(1, 2)
    vector = logcov[:, triangle[0], triangle[1]]
    vector[:, triangle[0] != triangle[1]] *= math.sqrt(2.0)
    return vector

@torch.no_grad()
def logcov_descriptors(x: torch.Tensor, batch_size: int=64) -> torch.Tensor:
    values = _canonical(x)
    return torch.cat([joint_descriptors(values[start:start + batch_size])[0] for start in range(0, len(values), batch_size)])

@torch.no_grad()
def topology_logcov_descriptors(x: torch.Tensor) -> torch.Tensor:
    return joint_descriptors(x)[1]

@torch.no_grad()
def joint_descriptors(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    values = _canonical(x)[:, 0].float()
    batch, _, length = values.shape
    device = values.device
    triangle = torch.triu_indices(CHANNELS, CHANNELS, device=device)
    graph = GRAPH_HIGHPASS.to(device=device, dtype=values.dtype)
    spectrum = torch.fft.rfft(values, dim=-1)
    frequencies = torch.fft.rfftfreq(length, d=1.0 / 250.0, device=device)
    covariances = []
    for low, high in BANDS:
        masked = torch.zeros_like(spectrum)
        keep = (frequencies >= low) & (frequencies < high)
        masked[..., keep] = spectrum[..., keep]
        filtered = torch.fft.irfft(masked, n=length, dim=-1)
        filtered = filtered - filtered.mean(-1, keepdim=True)
        covariance = filtered @ filtered.transpose(1, 2) / length
        covariances.extend((covariance, graph[None] @ covariance @ graph.t()[None]))
    vectors = _log_descriptor(torch.cat(covariances), triangle)
    rows = vectors.split(batch, dim=0)
    return (torch.cat((rows[0], rows[2], rows[4]), 1), torch.cat((rows[1], rows[3], rows[5]), 1))

class OpenBMIBandwiseCovarianceHead(CheckpointCompatibleModule):

    def __init__(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer('descriptor_mean', mean.float().clone())
        self.register_buffer('descriptor_std', std.float().clone())
        self.head = LinearWithConstraint(LOGCOV_FEATURES, NUM_CLASSES, max_norm=0.5, bias=True)

    def forward_descriptor(self, descriptor: torch.Tensor) -> torch.Tensor:
        values = (descriptor - self.descriptor_mean) / self.descriptor_std.clamp_min(1e-06)
        return self.head(values)

class OpenBMICoreRoutes(CheckpointCompatibleModule):

    def __init__(self, raw_mean: torch.Tensor, raw_std: torch.Tensor) -> None:
        super().__init__()
        self.temporal_spectral = OpenBMITemporalSpectralRoute()
        self.class_evidence_dynamics = OpenBMIClassEvidenceDynamicsRoute()
        self.temporally_indexed_morphology = OpenBMITemporallyIndexedMorphologyRoute()
        self.bandwise_covariance = OpenBMIBandwiseCovarianceHead(raw_mean, raw_std)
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

class OpenBMITopologyConditionedMorphologyRoute(_OpenBMILocalMixin, BCIC2bTopologyConditionedMorphologyRoute):

    def __init__(self) -> None:
        super().__init__()
        self.conv_depth = _spatial_depthwise()

class TRACEOpenBMITrunk(CheckpointCompatibleModule):
    candidate = 'TRACE_MAMBA_OPENBMI_SCIENTIFIC_TRUNK'

    def __init__(self, raw_mean, raw_std, topology_mean, topology_std):
        super().__init__()
        self.core_routes = OpenBMICoreRoutes(raw_mean, raw_std)
        devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(TOPOLOGY_INIT_SEED)
            self.topology_conditioned_morphology = OpenBMITopologyConditionedMorphologyRoute()
        self.register_buffer('topology_descriptor_mean', topology_mean.float().clone())
        self.register_buffer('topology_descriptor_std', topology_std.float().clone())
        count = sum((parameter.numel() for parameter in self.parameters()))
        if count != TRUNK_PARAMETERS:
            raise RuntimeError(f'OpenBMI trunk parameter mismatch: {count} != {TRUNK_PARAMETERS}')

    def topology_decomposition(self, descriptor):
        normalized = (descriptor - self.topology_descriptor_mean) / self.topology_descriptor_std.clamp_min(1e-06)
        head = self.core_routes.bandwise_covariance.head
        logits = head(normalized)
        weights = head.weight.view(NUM_CLASSES, len(BANDS), FEATURES_PER_BAND)
        bands = normalized.view(-1, len(BANDS), FEATURES_PER_BAND)
        band_logits = torch.einsum('bkd,ckd->bkc', bands, weights)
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
        four_neural = (parent['temporal_spectral_logits'] + parent['class_evidence_dynamics_logits'] + parent['temporally_indexed_morphology_logits'] + topology['sequence_logits']) / 4.0
        four_fused = 0.75 * four_neural + 0.25 * parent['bandwise_covariance_logits']
        fused = (1.0 - TOPOLOGY_ALPHA) * parent['final_logits'] + TOPOLOGY_ALPHA * four_fused
        return {'final_logits': fused, 'three_route_fused_logits': parent['final_logits'], 'three_route_logits': parent['three_route_logits'], 'temporal_spectral_logits': parent['temporal_spectral_logits'], 'class_evidence_dynamics_logits': parent['class_evidence_dynamics_logits'], 'temporally_indexed_morphology_logits': parent['temporally_indexed_morphology_logits'], 'topology_conditioned_morphology_logits': topology['sequence_logits'], 'bandwise_covariance_logits': parent['bandwise_covariance_logits'], 'topology_context_logits': topology_logits, 'topology_band_logits': topology_bands, 'topology_conditioned_morphology_tokens': topology['state_tokens'], 'topology_context_tokens': topology['prefix_token'], 'topology_conditioned_morphology_state': topology['state_output']}

    def forward(self, x, raw_descriptor, topology_descriptor):
        return self.diagnostic_forward(x, raw_descriptor, topology_descriptor)['final_logits']

class TRACEOpenBMI(CheckpointCompatibleModule):
    candidate = 'TRACE_MAMBA_OPENBMI_CLEAN'

    @legacy_keywords
    def __init__(self, trunk: TRACEOpenBMITrunk, residual_weight, keep):
        super().__init__()
        self.trunk = trunk
        self.residual_readout = nn.Linear(COMPACT_INPUT_DIM, 1, bias=False)
        self.residual_readout.weight.data.copy_(residual_weight)
        self.register_buffer('readout_indices', keep.clone().long())
        count = sum((parameter.numel() for parameter in self.parameters()))
        if count != TOTAL_PARAMETERS:
            raise RuntimeError(f'OpenBMI deployed parameter mismatch: {count} != {TOTAL_PARAMETERS}')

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
def parameter_report(model: nn.Module) -> dict[str, int]:
    return {'total': sum((parameter.numel() for parameter in model.parameters())), 'sequence_encoders': sum((parameter.numel() for name, parameter in model.named_parameters() if 'context_mamba' in name))}
__all__ = ['COMPACT_INPUT_DIM', 'LOGCOV_FEATURES', 'TRACEOpenBMITrunk', 'READOUT_INPUT_DIM', 'TOTAL_PARAMETERS', 'TRACEOpenBMI', 'TRUNK_PARAMETERS', 'joint_descriptors', 'logcov_descriptors', 'parameter_report', 'topology_logcov_descriptors']

def __getattr__(name):
    return legacy_attribute(globals(), name)
