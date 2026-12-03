"""Compatibility names for checkpoints and older TRACE Python clients."""

from functools import wraps

from torch import nn


CHECKPOINT_NAMES = {
    'core_routes': 'parent',
    'temporal_spectral': 'anchor_branch',
    'class_evidence_dynamics': 'evidence_branch',
    'temporally_indexed_morphology': 'phase_branch',
    'topology_conditioned_morphology': 'topology_phase_branch',
    'bandwise_covariance': 'connectivity_branch',
    'residual_readout': 'readout',
    'temporal_position_code': 'fixed_phase',
    'covariance_allocation': 'head_weight',
}

CLASS_ALIASES = {
    'AnchorBranch': 'TemporalSpectralRoute',
    'EvidenceMambaBranch': 'ClassEvidenceDynamicsRoute',
    'PhaseMambaBranch': 'TemporallyIndexedMorphologyRoute',
    'TopologyPhaseMambaBranch': 'TopologyConditionedMorphologyRoute',
    'LogCovHead': 'BandwiseCovarianceHead',
    'ParentBranches': 'CoreRoutes',
    'BCIC2bAnchor': 'BCIC2bTemporalSpectralRoute',
    'BCIC2bEvidence': 'BCIC2bClassEvidenceDynamicsRoute',
    'BCIC2bPhase': 'BCIC2bTemporallyIndexedMorphologyRoute',
    'BCIC2bTopologyPhase': 'BCIC2bTopologyConditionedMorphologyRoute',
    'BCIC2bLogCovHead': 'BCIC2bBandwiseCovarianceHead',
    'BCIC2bParent': 'BCIC2bCoreRoutes',
    'BCIC2bScientificTrunk': 'TRACE2bTrunk',
    'OpenBMIAnchor': 'OpenBMITemporalSpectralRoute',
    'OpenBMIEvidence': 'OpenBMIClassEvidenceDynamicsRoute',
    'OpenBMIPhase': 'OpenBMITemporallyIndexedMorphologyRoute',
    'OpenBMITopologyPhase': 'OpenBMITopologyConditionedMorphologyRoute',
    'OpenBMILogCovHead': 'OpenBMIBandwiseCovarianceHead',
    'OpenBMIParent': 'OpenBMICoreRoutes',
    'OpenBMIScientificTrunk': 'TRACEOpenBMITrunk',
    'TRACEMambaOpenBMI': 'TRACEOpenBMI',
    'VELAMamba': 'TRACE',
    'VELAMamba2b': 'TRACE2b',
    'RAW_LOGCOV_WEIGHT': 'COVARIANCE_ALLOCATION',
    'RESIDUAL_WEIGHT': 'RESIDUAL_SCALE',
    'sinusoidal_phase': 'sinusoidal_temporal_position',
    'FullEdgeHead2b': 'ResidualReadout2b',
}

OUTPUT_ALIASES = {
    'fused_logits': 'final_logits',
    'baseline_logits': 'base_logits',
    'edge_base_logits': 'base_logits',
    'compact_residual_logits': 'residual_logits',
    'edge_residual_logits': 'residual_logits',
    'anchor_logits': 'temporal_spectral_logits',
    'evidence_mamba_logits': 'class_evidence_dynamics_logits',
    'raw_phase_mamba_logits': 'temporally_indexed_morphology_logits',
    'phase_mamba_logits': 'temporally_indexed_morphology_logits',
    'topology_phase_mamba_logits': 'topology_conditioned_morphology_logits',
    'connectivity_logits': 'bandwise_covariance_logits',
    'topology_connectivity_logits': 'topology_context_logits',
    'anchor_features': 'temporal_spectral_features',
    'evidence_state_output': 'class_evidence_dynamics_state',
    'raw_phase_state_output': 'temporally_indexed_morphology_state',
    'phase_state_output': 'temporally_indexed_morphology_state',
    'topology_phase_state_output': 'topology_conditioned_morphology_state',
    'topology_state_output': 'topology_conditioned_morphology_state',
    'evidence_state_tokens': 'class_evidence_dynamics_tokens',
    'phase_state_tokens': 'temporally_indexed_morphology_tokens',
    'topology_state_tokens': 'topology_conditioned_morphology_tokens',
    'topology_prefix_token': 'topology_context_tokens',
    'deep_logits': 'sequence_logits',
    'tri_logits': 'three_route_logits',
    'parent_tri_logits': 'three_route_logits',
    'parent_fused_logits': 'three_route_fused_logits',
    'anchor': 'temporal_spectral',
    'evidence_branch': 'class_evidence_dynamics',
    'raw_phase_branch': 'temporally_indexed_morphology',
    'topology_phase_branch': 'topology_conditioned_morphology',
    'raw_logcov_head': 'bandwise_covariance',
    'compact_readout': 'residual_correction',
    'large_mamba': 'sequence_encoders',
    'scientific_trunk': 'trunk',
}


class CheckpointCompatibleModule(nn.Module):
    """Expose paper names without re-registering modules or checkpoint tensors."""

    def __getattr__(self, name):
        stored = CHECKPOINT_NAMES.get(name, name)
        if stored != name:
            return getattr(self, stored)
        return super().__getattr__(name)

    def __setattr__(self, name, value):
        super().__setattr__(CHECKPOINT_NAMES.get(name, name), value)

    def __delattr__(self, name):
        super().__delattr__(CHECKPOINT_NAMES.get(name, name))

    def register_buffer(self, name, tensor, persistent=True):
        return super().register_buffer(CHECKPOINT_NAMES.get(name, name), tensor, persistent)

    def __repr__(self):
        value = super().__repr__()
        for public, stored in CHECKPOINT_NAMES.items():
            value = value.replace(f'({stored}):', f'({public}):')
        return value


def checkpoint_key(name):
    """Translate a paper-facing parameter path to its serialized key."""
    return '.'.join((CHECKPOINT_NAMES.get(part, part) for part in name.split('.')))


def legacy_attribute(namespace, name):
    canonical = CLASS_ALIASES.get(name)
    if canonical is not None and canonical in namespace:
        return namespace[canonical]
    raise AttributeError(f"module {namespace.get('__name__')} has no attribute {name!r}")


def legacy_keywords(function):
    aliases = {
        'edge_weight': 'residual_weight',
        'anchor_features': 'temporal_spectral_features',
        'raw_phase_state': 'morphology_state',
    }

    @wraps(function)
    def wrapped(*args, **kwargs):
        for old, canonical in aliases.items():
            if old in kwargs:
                if canonical in kwargs:
                    raise TypeError(f'Pass only {canonical!r}, not both keyword names')
                kwargs[canonical] = kwargs.pop(old)
        return function(*args, **kwargs)
    return wrapped


class RouteOutputs(dict):
    """Iterate canonical keys while accepting old keys for direct lookup."""

    def __init__(self, values=()):
        entries = values.items() if hasattr(values, 'items') else values
        super().__init__(((OUTPUT_ALIASES.get(key, key), value) for key, value in entries))

    def __getitem__(self, key):
        return super().__getitem__(OUTPUT_ALIASES.get(key, key))

    def __setitem__(self, key, value):
        super().__setitem__(OUTPUT_ALIASES.get(key, key), value)

    def __contains__(self, key):
        return super().__contains__(OUTPUT_ALIASES.get(key, key))

    def get(self, key, default=None):
        return super().get(OUTPUT_ALIASES.get(key, key), default)


def paper_outputs(function):

    @wraps(function)
    def wrapped(*args, **kwargs):
        return RouteOutputs(function(*args, **kwargs))
    return wrapped
