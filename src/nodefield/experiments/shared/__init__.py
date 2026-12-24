"""Demo-oriented helpers for notebook workflows.

Exports are loaded lazily so importing a demo submodule does not require every
optional notebook/persistence dependency up front.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any


_EXPORTS = {
    "benchmark_regression_guidance": "nodefield.experiments.shared.workflows",
    "build_dataset": "nodefield.experiments.shared.workflows",
    "build_graph_generator": "nodefield.experiments.shared.workflows",
    "build_zinc_dataset": "nodefield.experiments.shared.workflows",
    "collect_oracle_trace_rows": "nodefield.reconstruction.oracle_trace",
    "compare_real_vs_generated": "nodefield.utils.visualization",
    "describe_resume_checkpoint": "nodefield.utils.storage",
    "draw_artificial_graphs": "nodefield.domains.artificial.rendering",
    "find_latest_checkpoint": "nodefield.utils.storage",
    "fit_graph_generator": "nodefield.experiments.shared.workflows",
    "infer_display_mode": "nodefield.utils.visualization",
    "list_saved_graph_generators": "nodefield.utils.persistence",
    "list_training_checkpoints": "nodefield.utils.storage",
    "load_artificial_hyperparameter_optimization_config": "nodefield.experiments.artificial.artificial_hyperparameter_optimization",
    "load_graph_generator": "nodefield.utils.persistence",
    "load_zinc_hyperparameter_optimization_config": "nodefield.experiments.molecular.hyperparameter_optimization",
    "offset_neg_graphs": "nodefield.utils.visualization",
    "oracle_trace_frame": "nodefield.reconstruction.oracle_trace",
    "parse_oracle_trace_title": "nodefield.reconstruction.oracle_trace",
    "plot_label_histogram_alignment": "nodefield.utils.visualization",
    "plot_networkx_graphs": "nodefield.utils.visualization",
    "plot_sample": "nodefield.utils.visualization",
    "plot_similarity_distribution_with_iqr": "nodefield.utils.visualization",
    "prepare_experiment": "nodefield.experiments.shared.workflows",
    "prepare_zinc_data_split": "nodefield.experiments.shared.workflows",
    "run_artificial_hyperparameter_optimization": "nodefield.experiments.artificial.artificial_hyperparameter_optimization",
    "run_label_histogram_analysis": "nodefield.utils.visualization",
    "run_zinc_hyperparameter_optimization": "nodefield.experiments.molecular.hyperparameter_optimization",
    "sample_hyperparameter_configuration": "nodefield.experiments.shared.workflows",
    "sample_positive_endpoint_pair": "nodefield.utils.visualization",
    "score_graph_generator_feasible_rate": "nodefield.experiments.shared.workflows",
    "save_graph_generator": "nodefield.utils.persistence",
    "select_pos_neg": "nodefield.utils.visualization",
    "show_molecules": "nodefield.utils.visualization",
    "show_samples": "nodefield.utils.visualization",
    "summarize_artificial_hyperparameter_results": "nodefield.experiments.artificial.artificial_hyperparameter_optimization",
    "summarize_label_histogram_alignment": "nodefield.utils.visualization",
    "summarize_zinc_hyperparameter_results": "nodefield.experiments.molecular.hyperparameter_optimization",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Load demo exports on first access."""
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(module_name, package=__name__)
    value = getattr(module, name)
    globals()[name] = value
    return value
