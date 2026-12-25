import itertools

from nodefield.experiments.shared.component_ablation_reporting import factorial_effects, factorial_interactions


def test_factorial_effects_use_paired_query_and_greater_is_better():
    reports = {}
    for a, f, d in itertools.product((0, 1), repeat=3):
        arm = f"A{a}F{f}D{d}"
        reports[arm] = [
            {"rows": [{"query": i, "seed": seed, "stage": "final",
                       "structural_error": 20+i-2*a-3*f+d}
                      for i in range(3)]}
            for seed in (1, 2)]
    result = factorial_effects({"domain": "artificial", "evaluations": reports})
    avg = result[result.comparison == "Factorial average"].set_index("factor")
    assert avg.effect.to_dict() == {"Autoregressive": 2., "Feedback": 3., "Self-distillation": -1.}
    assert avg.queries.tolist() == [3, 3, 3]

    interactions = factorial_interactions({"domain": "artificial", "evaluations": reports})
    assert (interactions.effect == 0.).all()
