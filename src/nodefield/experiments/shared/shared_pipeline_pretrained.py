"""Replay fitted joint-field models via the same public API in both domains."""
from pathlib import Path
import torch
from nodefield import NodeField
from nodefield.experiments.shared.reflection_study_data import ReflectionStudySettings, prepare_data


def replay_pretrained(root: Path):
    """Four held-out conditions per domain, from documented current checkpoints."""
    folder=Path(root)/".artifacts/runs/abstract-priority/20261225T151500"
    torch.set_num_threads(1)
    results={}
    for domain,arm in (("artificial","artificial_wide"),("molecular","nsppk_sum")):
        path=folder/arm
        data=prepare_data(path,settings=ReflectionStudySettings(
            replay_count=1,teacher_count=1,validation_count=1,test_count=4),encode=False)
        q=data.test_conditions
        model=NodeField.load(path,device="cpu")
        candidates=model.generate(q)
        results[domain]=candidates
        results[domain+"_conditions"]=q
        if domain=="artificial":
            scores=[model.domain_adapter.evaluate(c,g) for c,g in zip(q,candidates)]
            results["artificial_scores"]=[dict(s,exact_class=s["exact"]) for s in scores]
    return results
