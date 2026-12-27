"""Transfer the molecular repeated-head-snapshot recipe to the artificial domain."""
from pathlib import Path
from time import perf_counter
import json

import pandas as pd
import torch

from nodefield import NodeField
from .abstract_anchor_refinement import _study_data
from .reconstruction_supervision import replay_batches
from .flow_study import evaluate_draws


def refresh_transfer_study(arm, output, *, train_limit=2048, steps=400,
                           refresh_interval=100, seed=3951, validation_seed=3971,
                           test_seed=3972, device="mps", workers=3):
    """No domain-specific change in head training or graph decoding.

    Fixed encoder, field, learned condition observer and support. Compare the
    original and matched single-snapshot/repeated-snapshot head adaptation.
    This is a prespecified transfer ablation; test all three arms, not just
    the best development condition.
    """
    arm,output=Path(arm),Path(output)
    output.mkdir(parents=True,exist_ok=True)
    protocol,manifest,train,val,test=_study_data(arm,train_limit=train_limit)
    cache=output/"replay.pt"
    if cache.exists():
        real=torch.load(cache,map_location="cpu",weights_only=False)
    else:
        initial=NodeField.load(arm/"model.pkl",device="cpu")
        initial.domain_adapter.workers=workers
        real=replay_batches(initial,manifest,train,batch_size=128)
        torch.save(real,cache)
    (output/"protocol.json").write_text(json.dumps(dict(source=str(arm.resolve()),
        domain=protocol["domain"],train_count=len(train),validation_count=len(val),test_count=len(test),
        steps=steps,refresh_interval=refresh_interval,seed=seed,validation_seed=validation_seed,
        test_seed=test_seed,fraction=.5),indent=2))
    records=[]
    for label,interval in (("original",None),("static",None),("repeated",refresh_interval)):
        model=NodeField.load(arm/"model.pkl",device=device)
        model.domain_adapter.workers=workers
        start=perf_counter()
        if label!="original":
            h=model.fit_head_on_samples(lambda:iter(real),steps=steps,
                max_examples=train_limit,generated_fraction=.5,seed=seed,
                sample_refresh_interval=interval,verbose=1)
            pd.DataFrame(h).to_csv(output/f"{label}_training.csv",index=False)
            path=output/label;path.mkdir(exist_ok=True);model.save(path/"model.pkl")
        elapsed=perf_counter()-start
        for split,refs,s in (("validation",val,validation_seed),("test",test,test_seed)):
            table,div,timing=evaluate_draws(model,refs,draws=3,seed=s)
            table.to_csv(output/f"{split}_{label}.csv",index=False)
            div.to_csv(output/f"{split}_{label}_diversity.csv",index=False)
            keys=("relative_l2","valid") if protocol["domain"]=="molecular" else ("structural_error","exact")
            group=table.groupby("query")
            row=dict(arm=label,split=split,training_seconds=elapsed,queries=len(refs),
                     **{k:float(group[k].mean().mean()) for k in
                        (*keys,"feasible","violations","relative_context_error","head_edge_ap","decoded")},
                     **timing)
            records.append(row)
            pd.DataFrame(records).to_csv(output/"summary.csv",index=False)
            print(row,flush=True)
    return pd.DataFrame(records)


def matched_schedule_repeat(arm, replay_path, output, *, seed=5279, device="mps",
                            validation_seed=3971, test_seed=3972,
                            complement_seed=4972):
    """Same four synthetic snapshots, fixed updates, two different schedules.

    Run a prespecified training-seed repeat on the same fitted checkpoint and
    two held-out query panels. Compare all four draws upfront with four
    sequential 100-update refreshes. This is not test-based model selection.
    """
    from .decoder_fidelity_study import evaluate, fingerprint, register_decoder_checkpoint
    from .error_sources import heldout_references
    arm,output=Path(arm),Path(output)
    output.mkdir(parents=True,exist_ok=True)
    replay=torch.load(replay_path,map_location="cpu",weights_only=False)
    complement=heldout_references(replay["manifest"],limit=64,
                          seed=replay["protocol"].get("reference_seed",291))
    results=[]
    for name,draws,refresh in (("repeated",1,100),("static_four",4,400)):
        model=NodeField.load(arm/"model.pkl",device=device)
        model.domain_adapter.workers=2
        before=fingerprint(model.backbone);start=perf_counter()
        h=model.fit_head_on_samples(lambda:iter(replay["batches"]),steps=400,
            generated_fraction=.5,max_examples=2048,learning_rate=2e-4,seed=seed,
            sample_draws=draws,sample_refresh_interval=refresh,verbose=1)
        elapsed=perf_counter()-start
        path=output/name;path.mkdir(exist_ok=True)
        pd.DataFrame(h).to_csv(path/"history.csv",index=False)
        assert fingerprint(model.backbone)==before
        model.save(path/"model.pkl")
        for label,refs,s in (("panel36",replay["test"],test_seed),
                             ("panel64",complement,complement_seed)):
            row=evaluate(model,refs,path,label,"test",seed=s,draws=3)
            results.append(dict(arm=name,panel=label,training_seconds=elapsed,**row))
        register_decoder_checkpoint(path/"model.pkl",arm,path,experiment=
            f"four-snapshot schedule confirmation seed {seed}: {name}")
        pd.DataFrame(results).to_csv(output/"test.csv",index=False)
    (output/"protocol.json").write_text(json.dumps(dict(source=str(arm.resolve()),
        training_seed=seed,steps=400,generated_fraction=.5,examples=2048,
        same_four_draws=True,test_seeds=[test_seed,complement_seed]),indent=2))
    return pd.DataFrame(results)
