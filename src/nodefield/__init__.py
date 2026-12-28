"""Public interfaces of the current conditional graph generator."""
from importlib import import_module

_EXPORT_GROUPS = {'context.graph_condition': ('GraphConditionRegressor',),
                  'context.graph_condition_mlp': ('ResidualMLPRegressor',),
 'context.context_reconstruction': ('ContextReconstruction', 'ContextReconstructionSettings'),
 'reconstruction.typed_reconstruction': ('GenericTypedDecoder',),
 'graph_adapter': ('GraphAdapter', 'NSPPKCondition', 'MetadataCondition', 'NodeSumCondition'),
 'representation.distance_pairs': ('DistancePairNodeTransformer', 'distance_pair_features', 'distance_fragment_shells', 'operator_distance_pair_features', 'abstractgraph_pair_operators'),
 'representation.operator_blocks': ('OperatorBlockNodeTransformer', 'operator_node_features', 'unlabeled_shortest_path_operators'),
 'representation.block_projection': ('BlockTruncatedSVD',),
 'representation.graph_support': ('FeasibilityDecomposition', 'ParameterQualityEstimator'),
 'generation.joint_set': ('ConditionalJointSet',),
 'generation.conditional_flow': ('ConditionalFlowSet',),
 'generation.learned_request': ('LearnedRequestPlanner',),
 'representation.abstract_structure_nodes': ('AbstractStructureNodeEncoder',),
 'representation.structural_feasibility': ('StructuralFeasibilityEstimator',),
 'training.graph_augmentation': ('GraphAugmentationSettings', 'GraphAugmentationResult', 'augment_graphs'),
 'training.condition_exploration': ('sample_nearby_interpolations', 'sample_neighbor_displacements'),
 'training.feasibility_exploration': ('FeasibilityGuidance',),
 'training.decoder_preferences': ('DecoderPreferenceSettings',),
 'training.feasibility_learning': ('FeasibilityLearningSettings',),
 'training.experimental_learning': ('ExperimentalLearningSettings',
                                    'ExperimentalLearningResult',
                                    'ExperimentalRound',
                                    'ExperimentalExample'),
 'optimization.types': ('OptimizationSettings', 'OptimizationResult'),
 'pipeline': ('NodeField',),
 'settings': ('PipelineSettings', 'TrainingSettings', 'GenerationSettings'),
 'contracts': ('RequestPlan', 'EncodedBatch', 'NodeProposal', 'GraphCandidate'),
 'reconstruction.typed_graph_head': ('TypedGraphHead',)}
_EXPORTS = {name: module for module, names in _EXPORT_GROUPS.items() for name in names}
__all__ = list(_EXPORTS)


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(name)
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
