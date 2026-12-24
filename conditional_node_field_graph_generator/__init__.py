"""Maintained NodeField modules."""

__all__ = [
    "RecurrentNodeFieldState",
    "RecurrentNodeFieldTrajectory",
    "RecurrentIntervention",
    "ConditionalNodeFieldGraphDecoder",
    "ConditionalNodeFieldGraphGenerator",
    "ConditionalNodeFieldGenerator",
    "ConditionalMixtureProposal",
    "NodeMixtureProposal",
    "ProposalReconstructionHead",
    "refine_embedding_adjacency",
    "reencode_adjacency",
    "GraphReencoder",
    "GraphConstraints",
    "RewireMoves",
    "SearchConfig",
    "EmbeddingObjective",
    "FunctionalObjective",
    "ObjectiveEvaluation",
    "ScoredState",
    "EdgeMove",
    "MoveContext",
    "ReencodingResult",
    "ReencodingStats",
    "ReencodingTrace",
    "reencode_graph",
    "GraphMatrixCodec",
    "IsomorphicEncoderCache",
    "EncoderCacheInfo",
    "connected_probability_initialization",
    "feasibility_effort_map",
    "resolve_feasibility_effort",
    "ConditionalJointSet",
    "TypedGraphHead",
    "CandidateFeedbackBatch",
    "ConditionFeedback",
    "FeedbackTerm",
    "DirectDescriptorFeedback",
    "ScalarErrorFeedback",
]


def __getattr__(name: str):
    if name in {"CandidateFeedbackBatch", "ConditionFeedback", "FeedbackTerm",
                "DirectDescriptorFeedback", "ScalarErrorFeedback"}:
        from . import condition_feedback
        return getattr(condition_feedback, name)
    if name == "ConditionalJointSet":
        from .joint_set import ConditionalJointSet
        return ConditionalJointSet
    if name == "TypedGraphHead":
        from .typed_graph_head import TypedGraphHead
        return TypedGraphHead
    if name == "connected_probability_initialization":
        from .direct_graph_decoder import connected_probability_initialization
        return connected_probability_initialization
    if name in {
        "reencode_adjacency", "GraphReencoder", "GraphConstraints", "RewireMoves",
        "SearchConfig", "EmbeddingObjective", "FunctionalObjective", "ObjectiveEvaluation",
        "ScoredState", "EdgeMove", "MoveContext", "ReencodingResult",
        "ReencodingStats", "ReencodingTrace",
    }:
        from . import reencoding
        return getattr(reencoding, name)
    if name in {"reencode_graph", "GraphMatrixCodec"}:
        from . import graph_reencoding
        return getattr(graph_reencoding, name)
    if name in {"IsomorphicEncoderCache", "EncoderCacheInfo"}:
        from . import reencoding_cache
        return getattr(reencoding_cache, name)
    if name in {"ProposalReconstructionHead", "refine_embedding_adjacency"}:
        from . import proposal_reconstruction
        return getattr(proposal_reconstruction, name)
    if name in {"ConditionalMixtureProposal", "NodeMixtureProposal"}:
        from . import conditional_mixture_proposal
        return getattr(conditional_mixture_proposal, name)
    if name in {"RecurrentNodeFieldState", "RecurrentNodeFieldTrajectory"}:
        from . import recurrent_diagnostics
        return getattr(recurrent_diagnostics, name)
    if name == "RecurrentIntervention":
        from .recurrent_interventions import RecurrentIntervention
        return RecurrentIntervention
    if name == "ConditionalNodeFieldGenerator":
        from .conditional_node_field_generator import ConditionalNodeFieldGenerator

        return ConditionalNodeFieldGenerator
    if name == "ConditionalNodeFieldGraphDecoder":
        from .conditional_node_field_graph_decoder import ConditionalNodeFieldGraphDecoder

        return ConditionalNodeFieldGraphDecoder
    if name == "ConditionalNodeFieldGraphGenerator":
        from .conditional_node_field_graph_generator import ConditionalNodeFieldGraphGenerator

        return ConditionalNodeFieldGraphGenerator
    if name == "feasibility_effort_map":
        from .feasibility_effort import feasibility_effort_map

        return feasibility_effort_map
    if name == "resolve_feasibility_effort":
        from .feasibility_effort import resolve_feasibility_effort

        return resolve_feasibility_effort
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
