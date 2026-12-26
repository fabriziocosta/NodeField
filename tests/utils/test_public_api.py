import nodefield as graphgen


def test_package_exports_are_unique_resolvable_and_include_primary_api():
    assert len(graphgen.__all__) == len(set(graphgen.__all__))
    assert {"NodeField", "PipelineSettings", "ConditionalJointSet", "ContextReconstruction"}.issubset(graphgen.__all__)
    forbidden={"ConditionalNodeFieldGenerator","ConditionalNodeFieldGraphDecoder",
               "ConditionalNodeFieldGraphGenerator","ConditionalMixtureProposal","MixtureInitializedField"}
    assert forbidden.isdisjoint(graphgen.__all__)
    for name in graphgen.__all__:
        assert getattr(graphgen, name) is not None


def test_retired_symbols_are_not_exported():
    assert not hasattr(graphgen, "GraphReencoder")
    assert not hasattr(graphgen, "DenoisingRefiner")
    assert not hasattr(graphgen, "ConditionGuidedMoves")
