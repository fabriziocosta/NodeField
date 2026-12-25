"""Reflective learning on fractional NSPPK conditions between real molecules.

The endpoints of every interpolated training condition belong to the original
training partition; validation/test endpoints come from disjoint scaffold
partitions. No reference graph is asserted for fractional vectors.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import time

import numpy as np
import torch

from nodefield.domains.molecular.study import molecular_corpus
from nodefield.experiments.runner import ExperimentConfig, _batch
from nodefield.pipeline import GenerationSettings, NodeField, TrainingSettings


def nearby_arcs(conditions, count, seed, *, min_cosine=.55, max_cosine=.97):
    """Choose distinct pairs with equal counts and close, nonidentical descriptors."""
    q = np.asarray(conditions, dtype=np.float32)
    rng = np.random.default_rng(seed)
    norm = q / np.maximum(1e-12, np.linalg.norm(q, axis=1, keepdims=True))
    groups = {}
    for i, row in enumerate(q):
        groups.setdefault((int(row[0]), int(row[1])), []).append(i)
    permitted = [np.asarray(group) for group in groups.values() if len(group) > 1]
    if not permitted:
        raise ValueError("No equal-inventory endpoint pairs")
    weights = np.array([len(g) for g in permitted], float)
    weights /= weights.sum()
    seen, records = set(), []
    for _ in range(max(1000, 100 * count)):
        group = permitted[rng.choice(len(permitted), p=weights)]
        i = int(rng.choice(group))
        sim = norm[group] @ norm[i]
        good = (group != i) & (sim >= min_cosine) & (sim <= max_cosine)
        if not good.any():
            continue
        eligible = group[good]
        # Close to a local neighborhood, without repeatedly selecting one pair.
        close = eligible[np.argsort(sim[good])[-min(8, len(eligible)):]]
        j = int(rng.choice(close))
        key = tuple(sorted((i, j)))
        if key in seen:
            continue
        seen.add(key)
        alpha = float(rng.choice([.25, .5, .75]))
        requested = (1-alpha)*q[i] + alpha*q[j]
        records.append((i, j, alpha, requested))
        if len(records) == count:
            return records
    if not records:
        raise ValueError("No interpolation pairs met similarity bounds")
    return records


def _config(manifest, device):
    cfg = dict(manifest["config"])
    cfg["device"] = device
    cfg["training"] = TrainingSettings(**cfg["training"])
    cfg["generation"] = GenerationSettings(**cfg["generation"])
    return ExperimentConfig(**cfg)


def prepare_inputs(checkpoint, *, train_count=1536, teacher_queries=384,
                   val_count=192, test_count=512, test_queries=80, seed=610):
    """Load immutable pretrained representation and prepare a training-only replay."""
    checkpoint = Path(checkpoint)
    manifest = json.loads((checkpoint.parent/"manifest.json").read_text())
    provenance = manifest["dataset"]
    corpus = molecular_corpus(provenance["path"],
        seed=provenance["seed"], train_count=provenance["train_count"],
        heldout_count=test_count, validation_count=provenance["validation_count"],
        validation_fraction=provenance["validation_fraction"],
        min_size=provenance["min_size"], max_size=provenance["max_size"],
        streaming=False)
    model = NodeField.load(checkpoint, device="cpu")
    model.domain_adapter.workers = 2
    config = _config(manifest, "cpu")
    rng = np.random.default_rng(seed)
    all_train = list(corpus.train())
    train = [all_train[i] for i in rng.choice(len(all_train),
                                                   min(train_count, len(all_train)),
                                                   replace=False)]
    validation = list(corpus.validation())[:val_count]
    test = list(corpus.heldout())
    domain = model.domain_adapter
    train_records = domain.encode(train)
    val_records = domain.encode(validation)
    def batched(records):
        return [_batch(domain, None, config, raw=records[i:i+32])
                for i in range(0, len(records), 32)]
    # Actual descriptors of endpoints; vectors of desired N/E remain exact.
    train_arcs = nearby_arcs(np.stack([r.condition for r in train_records]),
                             teacher_queries, seed+1)
    val_arcs = nearby_arcs(np.stack([r.condition for r in val_records]),
                           min(48, test_queries), seed+2)
    test_arcs = nearby_arcs(domain.conditions(test), test_queries, seed+3)
    return model, batched(train_records), batched(val_records), train_arcs, val_arcs, test_arcs, manifest


def evaluate_arc_conditions(model, records, *, seed, draws, use_feasibility=None):
    """One matched evaluation per fractional query, including invalid returns."""
    q = np.stack([r[-1] for r in records])
    original = model.settings
    model.settings = replace(original, generation=replace(original.generation,
                       draws=draws, refine_rounds=0))
    try:
        t = time.perf_counter()
        candidates = model.generate(q, seed=seed, use_feasibility=use_feasibility)
        elapsed = time.perf_counter()-t
    finally:
        model.settings = original
    metrics = []
    for (a,b,alpha,condition), candidate in zip(records, candidates):
        row = model.domain_adapter.evaluate(condition, candidate)
        metrics.append({"endpoint_a":a, "endpoint_b":b, "alpha":alpha, **row})
    return dict(rows=metrics, seconds=elapsed, draws=draws)




def evaluate_arc_portfolio(baseline, reflected, records, *, seed, draws=4,
                           use_feasibility=None):
    """Fixed 50:50 proposer portfolio without changing the total decode budget."""
    if draws < 2 or draws % 2:
        raise ValueError("Portfolio requires an even draw budget")
    half=draws//2
    q=np.stack([r[-1] for r in records])
    start=time.perf_counter()
    def generate(model,offset):
        saved=model.settings
        model.settings=replace(saved,generation=replace(saved.generation,
                               draws=half,refine_rounds=0))
        try:
            return model.generate(q,seed=seed+offset,use_feasibility=use_feasibility)
        finally:
            model.settings=saved
    a,b=generate(baseline,0),generate(reflected,half)
    rows=[]
    for (i,j,t,condition),first,second in zip(records,a,b):
        pool=[c for c in (first,second) if c is not None]
        best=pool[int(np.argmin(baseline._score(condition,pool)))] if pool else None
        rows.append(dict(endpoint_a=i,endpoint_b=j,alpha=t,
                         **baseline.domain_adapter.evaluate(condition,best)))
    return dict(rows=rows,seconds=time.perf_counter()-start,draws=draws)


def run_arc_portfolio(args,val,test):
    """Predeclared illustrative portfolio; not evidence of student-only improvement."""
    selection=load_arc_report(args.output,"grid_selection.json")
    selected=selection["chosen_reflective"]
    base=NodeField.load(args.checkpoint,device="cpu")
    student=NodeField.load(args.output/f"grid_{selected}.pkl",device="cpu")
    for model in (base,student):
        model.domain_adapter.workers=1
    comparisons={}
    for panel,records in (("validation",val),("test",test)):
        for seed in (args.seed+7,args.seed+8):
            for gate in ("strict","hard"):
                key=f"{panel}_{seed}_{gate}_4"
                comparisons[key]=evaluate_arc_portfolio(base,student,records,seed=seed,
                    use_feasibility=False if gate=="hard" else None)
                print(key,arc_summary(comparisons[key]),flush=True)
    (args.output/"portfolio.json").write_text(json.dumps({
        "selected_reflective":selected,"evaluations":comparisons},indent=2,allow_nan=False))


def arc_summary(evaluation):
    """Never let invalid returns silently disappear from the primary metric."""
    rows = evaluation["rows"]
    valid = [r for r in rows if r["valid"]]
    return dict(requested=len(rows), valid=len(valid),
                all_cosine=float(np.mean([r["cosine"] if r["valid"] else 0. for r in rows])),
                valid_cosine=float(np.mean([r["cosine"] for r in valid])) if valid else None,
                valid_relative_l2=float(np.mean([r["relative_l2"] for r in valid])) if valid else None,
                seconds=evaluation["seconds"])



def _run_arc_policy(args, policy):
    from nodefield import ExperimentalLearningSettings
    torch.set_num_threads(max(1, args.threads//max(1,args.grid_workers)))
    name, fraction, lr, min_gain, preference = policy
    path=args.output/f"grid_{name}.json"
    if path.exists() and (args.output/f"grid_{name}.pkl").exists():
        return name,json.loads(path.read_text())
    inputs=torch.load(args.output/"inputs.pt",weights_only=False)
    replay,validation=inputs["replay"],inputs["validation"]
    train,val=inputs["train"],inputs["val"]
    q=np.stack([r[-1] for r in train])
    examples=(None if fraction==1 else torch.load(
              args.output/"teacher_cache.pt",weights_only=False))
    model = NodeField.load(args.checkpoint, device="cpu")
    model.domain_adapter.workers = 1
    extra = {"preference_weight": preference} if preference else {}
    if name.startswith("align"):
        extra.update(teacher_alignment_steps=8, teacher_alignment_lr=.02,
                     teacher_alignment_anchor=.5, teacher_alignment_radius=.1)
    settings = ExperimentalLearningSettings(rounds=1, steps_per_round=args.steps,
        teacher_draws=args.teacher_draws, search_budget=args.search_budget,
        batch_size=32, replay_fraction=fraction, learning_rate=lr,
        min_relative_gain=min_gain, seed=args.seed, restore_best=False, **extra)
    result=model.learn_from_experiments(q,lambda:iter(replay),settings=settings,
               validation_batches=lambda:iter(validation),cached_examples=examples,verbose=0)
    model.save(args.output/f"grid_{name}.pkl")
    evals={
        "strict_4":evaluate_arc_conditions(model,val,seed=args.seed+7,draws=4),
        "strict_1":evaluate_arc_conditions(model,val,seed=args.seed+7,draws=1),
        "hard_1":evaluate_arc_conditions(model,val,seed=args.seed+7,draws=1,use_feasibility=False),
    }
    data=dict(settings=asdict(settings),statistics=result.statistics,
              rounds=[asdict(r) for r in result.rounds],
              summary={k:arc_summary(v) for k,v in evals.items()},validation=evals)
    path.write_text(json.dumps(data,indent=2,allow_nan=False))
    print(name,data["summary"],flush=True)
    return name,data

def run_validation_grid(args, replay, validation, train, val, test):
    """Select a student from cached *training-only* teachers; never tune on test."""
    from dataclasses import fields
    from nodefield import ExperimentalLearningSettings
    # Common optimizer graph-count budget; replay-only is an explicit control.
    policies = [
        ("real", 1.0, 1e-4, .025, 0.0),
        ("real_low_lr", 1.0, 5e-5, .025, 0.0),
        ("mix50", .5, 1e-4, .025, 0.0),
        ("mix75", .75, 1e-4, .025, 0.0),
        ("mix75_low_lr", .75, 5e-5, .025, 0.0),
        ("mix75_high_gain", .75, 1e-4, .15, 0.0),
    ]
    if "preference_weight" in {f.name for f in fields(ExperimentalLearningSettings)}:
        policies += [("prefer75", .75, 1e-4, .025, .2),
                     ("prefer50", .5, 1e-4, .025, .2)]
    if "teacher_alignment_steps" in {f.name for f in fields(ExperimentalLearningSettings)}:
        policies += [("align75", .75, 1e-4, .025, 0.0),
                     ("align_prefer75", .75, 1e-4, .025, .2)]
    if args.grid_workers > 1:
        from joblib import Parallel, delayed
        pairs=Parallel(n_jobs=args.grid_workers,backend="loky")(
            delayed(_run_arc_policy)(args, policy) for policy in policies)
    else:
        pairs=[_run_arc_policy(args, policy) for policy in policies]
    results=dict(pairs)
    score = lambda name: (results[name]["summary"]["strict_4"]["all_cosine"],
                          results[name]["summary"]["hard_1"]["all_cosine"])
    chosen = max((p[0] for p in policies if p[1] < 1), key=score)
    control = max((p[0] for p in policies if p[1] == 1), key=score)
    summary = dict(chosen_reflective=chosen, chosen_real=control,
                   criterion="validation four-draw all-request cosine; tie: first hard-valid cosine",
                   variants={name:dict(settings=r["settings"],statistics=r["statistics"],
                             summary=r["summary"]) for name,r in results.items()})
    (args.output/"grid_selection.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    print("Selected using validation only", chosen, control, flush=True)
    if args.grid_validation_only:
        return
    evaluations = {}
    for name in ("baseline", chosen, control):
        checkpoint = args.checkpoint if name=="baseline" else args.output/f"grid_{name}.pkl"
        model = NodeField.load(checkpoint,device="cpu")
        model.domain_adapter.workers=2
        for seed in (args.seed+7, args.seed+8):
            for gate in ("strict","hard"):
                for draws in (1,4):
                    key=f"{name}_{seed}_{gate}_{draws}"
                    evaluations[key]=evaluate_arc_conditions(
                        model,test,seed=seed,draws=draws,
                        use_feasibility=False if gate=="hard" else None)
                    print(key,arc_summary(evaluations[key]),flush=True)
    (args.output/"grid_test.json").write_text(json.dumps(evaluations,indent=2,allow_nan=False))



def load_arc_report(folder, name):
    """Load committed compressed results or the uncompressed local run output."""
    import gzip
    folder = Path(folder)
    file = folder/name
    if file.exists():
        return json.loads(file.read_text())
    with gzip.open(folder/(name+".gz"),"rt") as stream:
        return json.load(stream)


def primary_arc_table(folder, *, panel="test"):
    """Paired fixed-budget interpolation experiment, with explicit validity."""
    import pandas as pd
    rows=[]
    for arm in ("baseline","real","reflect"):
        data=load_arc_report(folder,arm+".json")
        for draws in (1,4):
            result=arc_summary(data[f"{panel}_{draws}"])
            rows.append(dict(arm=arm,draws=draws,**result))
    return pd.DataFrame(rows)


def grid_arc_table(folder):
    """Aggregate repeat-seed grid test results without treating draws as tasks."""
    import pandas as pd
    data=load_arc_report(folder,"grid_test.json")
    select=load_arc_report(folder,"grid_selection.json")
    rows=[]
    names=("baseline",select["chosen_real"],select["chosen_reflective"])
    for name in names:
        for gate in ("strict","hard"):
            for draws in (1,4):
                matching=[v for k,v in data.items()
                          if k.startswith(name+"_") and k.endswith(f"_{gate}_{draws}")]
                if not matching:
                    continue
                summaries=[arc_summary(v) for v in matching]
                pooled={"rows":[r for v in matching for r in v["rows"]],
                        "seconds":sum(v["seconds"] for v in matching)/len(matching)}
                rows.append(dict(arm=name,gate=gate,draws=draws,
                                 seeds=len(summaries),**arc_summary(pooled)))
    return pd.DataFrame(rows)



def paired_arc_change(candidate, reference, *, bootstrap_samples=4000, seed=42):
    """Pair by distinct condition; seeds/draws are repeated measures, not tasks."""
    if len(candidate) != len(reference) or not candidate:
        raise ValueError("Pair equal sets of evaluations")
    def keys(rows):
        return [(r["endpoint_a"],r["endpoint_b"],r["alpha"]) for r in rows]
    n=len(candidate[0]["rows"])
    expected=keys(candidate[0]["rows"])
    diffs=[]; valid_diffs=[]; l2_diffs=[]
    for a,b in zip(candidate,reference):
        ar,br=a["rows"],b["rows"]
        if keys(ar)!=expected or keys(br)!=expected:
            raise ValueError("Condition order differs in the paired outcomes")
        diffs.append([(x["cosine"] if x["valid"] else 0.)-
                      (y["cosine"] if y["valid"] else 0.) for x,y in zip(ar,br)])
        valid_diffs.append([int(x["valid"])-int(y["valid"]) for x,y in zip(ar,br)])
        l2_diffs.append([x["relative_l2"]-y["relative_l2"]
                       if x["valid"] and y["valid"] else np.nan for x,y in zip(ar,br)])
    rng=np.random.default_rng(seed)
    def summarize(values):
        # Average repeated seeds per query before resampling whole queries.
        a=np.asarray(values,dtype=float)
        known=np.isfinite(a).sum(0)
        v=np.divide(np.nansum(a,axis=0),known,out=np.full(n,np.nan),where=known>0)
        v=v[np.isfinite(v)]
        if not len(v):
            return dict(mean=None,low=None,high=None,conditions=0,positive=0,negative=0)
        draws=rng.integers(0,len(v),size=(bootstrap_samples,len(v)))
        low,high=np.quantile(v[draws].mean(1),[.025,.975])
        return dict(mean=float(v.mean()),low=float(low),high=float(high),
                    conditions=len(v),positive=int((v>0).sum()),negative=int((v<0).sum()))
    return {"cosine":summarize(diffs),"validity":summarize(valid_diffs),
            "paired_valid_l2":summarize(l2_diffs)}


def arc_comparison_table(folder, *, grid=False):
    import pandas as pd
    rows=[]
    if grid:
        data=load_arc_report(folder,"grid_test.json")
        selection=load_arc_report(folder,"grid_selection.json")
        student=selection["chosen_reflective"]
        controls=("baseline",selection["chosen_real"])
        gates=("strict","hard")
        def gather(arm,gate,draws):
            return [v for k,v in sorted(data.items())
                    if k.startswith(arm+"_") and k.endswith(f"_{gate}_{draws}")]
    else:
        student="reflect"; controls=("baseline","real"); gates=("strict",)
        def gather(arm,gate,draws):
            return [load_arc_report(folder,arm+".json")[f"test_{draws}"]]
    for control in controls:
        for gate in gates:
            for draws in (1,4):
                a,b=gather(student,gate,draws),gather(control,gate,draws)
                change=paired_arc_change(a,b)
                for metric,v in change.items():
                    rows.append(dict(student=student,control=control,gate=gate,draws=draws,
                                     metric=metric,**v))
    return pd.DataFrame(rows)



def portfolio_comparison_table(folder, *, panel="test"):
    """Fixed total four-draw comparison to baseline and student portfolios."""
    import pandas as pd
    data=load_arc_report(folder,"portfolio.json")
    grid=load_arc_report(folder,"grid_test.json")
    selection=load_arc_report(folder,"grid_selection.json")
    student=selection["chosen_reflective"]
    out=[]
    for gate in ("strict","hard"):
        values=[v for k,v in sorted(data["evaluations"].items())
                if k.startswith(panel+"_") and k.endswith(f"_{gate}_4")]
        if panel!="test":
            continue
        for name in ("baseline",selection["chosen_real"],student):
            reference=[v for k,v in sorted(grid.items())
                       if k.startswith(name+"_") and k.endswith(f"_{gate}_4")]
            for metric,c in paired_arc_change(values,reference).items():
                out.append(dict(portfolio=f"baseline+{student}",control=name,
                                gate=gate,draws=4,metric=metric,**c))
    return pd.DataFrame(out)


def plot_arc_summary(folder, *, grid=False):
    """Show matched initial/final all-request fidelity and acceptance."""
    import matplotlib.pyplot as plt
    if grid:
        df=grid_arc_table(folder).query("gate == 'strict'")
    else:
        df=primary_arc_table(folder)
    fig,axs=plt.subplots(1,2,figsize=(10,3.7),constrained_layout=True)
    for ax,metric,title in ((axs[0],"all_cosine","All-request NSPPK cosine"),
                           (axs[1],"valid","Accepted graph count")):
        matrix=df.pivot(index="draws",columns="arm",values=metric)
        matrix.plot.bar(ax=ax,rot=0)
        ax.set_xlabel("Matched generator draws per condition")
        ax.set_title(title)
        ax.set_ylabel("Cosine (failed = 0)" if metric=="all_cosine" else "Accepted")
        ax.legend(fontsize=8)
    return fig


def plot_arc_examples(folder, *, n=3, draws=4):
    """Show the first prespecified held-out interpolation requests, not best wins."""
    import matplotlib.pyplot as plt
    from rdkit import Chem
    from rdkit.Chem import Draw
    arms=("baseline","real","reflect")
    outputs={arm:load_arc_report(folder,arm+".json")[f"test_{draws}"]["rows"]
             for arm in arms}
    n=min(n,len(outputs["baseline"]))
    fig,axs=plt.subplots(n,3,figsize=(10,2.7*n),squeeze=False,
                         constrained_layout=True)
    for i in range(n):
        for j,arm in enumerate(arms):
            row=outputs[arm][i]
            ax=axs[i,j]; ax.axis("off")
            if row["valid"]:
                img=Draw.MolToImage(Chem.MolFromSmiles(row["smiles"]),size=(320,240))
                ax.imshow(img)
                title=f"{arm}: cosine {row['cosine']:.3f}"
            else:
                title=f"{arm}: rejected"
            ax.set_title(f"t={row['alpha']:.2f} · {title}",fontsize=9)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--teacher-queries", type=int, default=384)
    parser.add_argument("--train-count", type=int, default=1536)
    parser.add_argument("--test-queries", type=int, default=80)
    parser.add_argument("--test-count", type=int, default=512)
    parser.add_argument("--seed", type=int, default=610)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--search-budget", type=int, default=12)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--reuse-inputs", action="store_true")
    parser.add_argument("--variant", choices=("reflect", "real", "teacher-cache", "grid", "portfolio"), default="reflect")
    parser.add_argument("--replay-fraction", type=float, default=.5)
    parser.add_argument("--teacher-draws", type=int, default=2)
    parser.add_argument("--grid-validation-only", action="store_true")
    parser.add_argument("--grid-workers", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.reuse_inputs:
        # The cache is produced by this experiment, never a downloaded pickle.
        inputs = torch.load(args.output/"inputs.pt", weights_only=False)
        replay, validation = inputs["replay"], inputs["validation"]
        train, val, test = inputs["train"], inputs["val"], inputs["test"]
        model = NodeField.load(args.checkpoint, device="cpu")
        model.domain_adapter.workers = 2
    else:
        model, replay, validation, train, val, test, manifest = prepare_inputs(
            args.checkpoint, train_count=args.train_count, teacher_queries=args.teacher_queries,
            test_queries=args.test_queries, test_count=args.test_count, seed=args.seed)
        torch.save(dict(replay=replay, validation=validation,
                        train=train, val=val, test=test), args.output/"inputs.pt")
        print("Prepared", len(train), len(val), len(test), flush=True)
        baseline = {}
        for name, arc in (("validation", val), ("test", test)):
            for draws in (1, 4):
                baseline[f"{name}_{draws}"] = evaluate_arc_conditions(model, arc, seed=args.seed+7, draws=draws)
        (args.output/"baseline.json").write_text(json.dumps(baseline, indent=2, allow_nan=False))
    if args.prepare_only:
        return
    from nodefield import ExperimentalLearningSettings
    if args.variant == "teacher-cache":
        settings = ExperimentalLearningSettings(rounds=1, steps_per_round=1,
            teacher_draws=args.teacher_draws, search_budget=args.search_budget,
            batch_size=32, replay_fraction=.5, learning_rate=args.learning_rate,
            seed=args.seed, restore_best=False)
        result = model.learn_from_experiments(np.stack([r[-1] for r in train]), lambda: iter(replay),
                               settings=settings, verbose=1)
        # Reusable only with the original starting checkpoint, not the updated student.
        torch.save(result.examples, args.output/"teacher_cache.pt")
        (args.output/"teacher_cache_metrics.json").write_text(json.dumps({
            "settings":asdict(settings), "statistics":result.statistics,
            "rounds":[asdict(r) for r in result.rounds]}, indent=2, allow_nan=False))
        return
    if args.variant == "grid":
        run_validation_grid(args, replay, validation, train, val, test)
        return
    if args.variant == "portfolio":
        run_arc_portfolio(args,val,test)
        return
    settings = ExperimentalLearningSettings(rounds=args.rounds, steps_per_round=args.steps,
        teacher_draws=args.teacher_draws, search_budget=args.search_budget,
        batch_size=32, replay_fraction=1.0 if args.variant=="real" else args.replay_fraction,
        learning_rate=args.learning_rate, min_relative_gain=.025,
        seed=args.seed, restore_best=False)
    # Predeclare the update count and do not select weights using test arcs.
    result = model.learn_from_experiments(np.stack([r[-1] for r in train]), lambda: iter(replay),
                           settings=settings, validation_batches=lambda: iter(validation),
                           verbose=1)
    reflection = dict(settings=asdict(settings), statistics=result.statistics,
                      rounds=[asdict(r) for r in result.rounds],
                      history=list(result.history),
                      teachers=[dict(round=r.round, query=r.query,
                                 initial=r.initial_error, final=r.final_error,
                                 accepted=r.accepted) for r in result.examples])
    (args.output/f"{args.variant}_training.json").write_text(
        json.dumps(reflection, indent=2, allow_nan=False))
    model.save(args.output/f"{args.variant}.pkl")
    print("Training complete:", result.statistics, flush=True)
    evaluation = {}
    for name, arc in (("validation", val), ("test", test)):
        for draws in (1, 4):
            evaluation[f"{name}_{draws}"] = evaluate_arc_conditions(model, arc, seed=args.seed+7, draws=draws)
    (args.output/f"{args.variant}.json").write_text(json.dumps(evaluation, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
