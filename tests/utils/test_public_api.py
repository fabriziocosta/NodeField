import nodefield as graphgen


def test_package_exports_are_unique_resolvable_and_include_primary_api():
    assert len(graphgen.__all__) == len(set(graphgen.__all__))
    assert {"NodeField", "PipelineSettings", "ConditionalJointSet", "ContextReconstruction"}.issubset(graphgen.__all__)
    forbidden={"ConditionalNodeFieldGenerator","ConditionalNodeFieldGraphDecoder",
               "ConditionalNodeFieldGraphGenerator","ConditionalMixtureProposal","MixtureInitializedField"}
    assert forbidden.isdisjoint(graphgen.__all__)
    for name in graphgen.__all__:
        assert getattr(graphgen, name) is not None


def test_high_level_exports_are_small_and_advanced_imports_stay_compatible():
    assert len(graphgen.__all__) <= 25
    assert "GraphStudy" in graphgen.__all__
    assert "OptimizationSettings" in graphgen.__all__
    from nodefield import GraphConditionPredictor
    from nodefield.context.reverse_graph_condition import GraphConditionPredictor as Owned
    assert GraphConditionPredictor is Owned
    assert "GraphConditionPredictor" not in graphgen.__all__
