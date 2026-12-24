"""Persistent CPU evaluation worker for independent molecular requests."""
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from threadpoolctl import threadpool_limits

_EVAL_MODEL=None
_LIMITER=None


def initialize_model(path):
    global _EVAL_MODEL,_LIMITER
    _LIMITER=threadpool_limits(limits=1)
    with open(path,"rb") as f:_EVAL_MODEL=load_trusted_artifact(f)


def evaluate_request(proposal,target,request,budget,seed):
    from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import evaluate_one
    if _EVAL_MODEL is None:raise RuntimeError("Evaluation worker not initialized")
    return evaluate_one(_EVAL_MODEL,proposal,target,request,budget,seed)


def evaluate_ablation(proposal,target,request,budget,seed):
    from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_ablations import evaluate_ablation_request
    if _EVAL_MODEL is None:raise RuntimeError("Evaluation worker not initialized")
    return evaluate_ablation_request(_EVAL_MODEL,proposal,target,request,budget,seed)


def evaluate_full_field(proposal,target,request,budget,seed):
    from conditional_node_field_graph_generator.experiments.run_molecular_nodefield_conditioning import evaluate_field_request
    if _EVAL_MODEL is None:raise RuntimeError("Evaluation worker not initialized")
    return evaluate_field_request(_EVAL_MODEL,proposal,target,request,budget,seed)


def evaluate_cycle_repair(*args):
    from conditional_node_field_graph_generator.experiments.run_molecular_cycle_repair import evaluate
    if _EVAL_MODEL is None:raise RuntimeError("Evaluation worker not initialized")
    return evaluate(_EVAL_MODEL,*args)


def evaluate_root_dictionary(proposal,target,request,budget,seed):
    from conditional_node_field_graph_generator.experiments.molecular_root_dictionary import eval_root_dictionary
    if _EVAL_MODEL is None:raise RuntimeError("Evaluation worker not initialized")
    return eval_root_dictionary(_EVAL_MODEL,proposal,target,request,budget,seed)


def evaluate_root_search_packet(*args):
    from conditional_node_field_graph_generator.experiments.replay_molecular_root_search import evaluate_root_search
    if _EVAL_MODEL is None:raise RuntimeError("Evaluation worker not initialized")
    return evaluate_root_search(_EVAL_MODEL,*args)


def evaluate_root_alternating(*args):
    from conditional_node_field_graph_generator.experiments.replay_molecular_root_alternating import evaluate
    if _EVAL_MODEL is None:raise RuntimeError("Evaluation worker not initialized")
    return evaluate(_EVAL_MODEL,*args)


def evaluate_retrieval_baseline(*args):
    from conditional_node_field_graph_generator.experiments.run_molecular_retrieval_baseline import evaluate
    if _EVAL_MODEL is None:raise RuntimeError("Evaluation worker not initialized")
    return evaluate(_EVAL_MODEL,*args)


def evaluate_typed_root_replay(*args):
    from conditional_node_field_graph_generator.experiments.replay_molecular_root_typed_head import evaluate
    if _EVAL_MODEL is None:raise RuntimeError("Evaluation worker not initialized")
    return evaluate(_EVAL_MODEL,*args)
