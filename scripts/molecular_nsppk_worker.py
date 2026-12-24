"""Persistent CPU evaluation worker for independent molecular requests."""
from joblib.externals import cloudpickle
from threadpoolctl import threadpool_limits

_EVAL_MODEL=None
_LIMITER=None


def initialize_model(path):
    global _EVAL_MODEL,_LIMITER
    _LIMITER=threadpool_limits(limits=1)
    with open(path,"rb") as f:_EVAL_MODEL=cloudpickle.load(f)


def evaluate_request(proposal,target,request,budget,seed):
    from scripts.run_molecular_nsppk_conditioning import evaluate_one
    if _EVAL_MODEL is None:raise RuntimeError("Evaluation worker not initialized")
    return evaluate_one(_EVAL_MODEL,proposal,target,request,budget,seed)
