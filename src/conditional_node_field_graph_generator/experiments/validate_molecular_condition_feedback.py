"""Independently verify all matched molecular feedback output graphs."""
from __future__ import annotations
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from joblib import Parallel,delayed,parallel_config
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import read_json_gz,molecule,fingerprint_similarity
from conditional_node_field_graph_generator.domains.molecular_features import typed_graph
from conditional_node_field_graph_generator.experiments.molecular_condition_critic import profile,structure_error

_MODEL=_CRITIC=None


def init(source,critic):
    global _MODEL,_CRITIC
    from conditional_node_field_graph_generator.experiments.molecular_condition_critic import load_critic
    with (Path(source)/"evaluation-model.pkl").open("rb") as f:_MODEL=load_trusted_artifact(f)
    _CRITIC=load_critic(critic)


def validate(row,p,t,source,critic):
    if _MODEL is None:init(source,critic)
    from rdkit import Chem
    if not row["valid"]:
        assert row["smiles"] is None or molecule(np.asarray(row["atoms"]),np.asarray(row["adjacency"])) is None
        return dict(valid=False)
    atoms=np.asarray(row["atoms"],int);a=np.asarray(row["adjacency"],np.int8);q=np.asarray(p["q"])
    assert np.array_equal(atoms,p["atoms"])
    mol=molecule(atoms,a,allow_aromatic=True);assert mol is not None
    smiles=Chem.MolToSmiles(mol,isomericSmiles=False)
    assert smiles==row["smiles"] and (smiles not in _MODEL.train_smiles)==row["novel"]
    assert len(a)==len(p["atoms"]) and np.count_nonzero(np.triu(a,1))==p["required_edges"]
    # Reference graph NSPPK transform, not the optimized search extractor.
    graph=typed_graph(atoms,a);raw=_MODEL.raw.graph_kernel.transform([graph]).toarray()[0]
    l2=float(np.linalg.norm(raw-q)/np.linalg.norm(q))
    cosine=float(np.dot(raw,q)/(np.linalg.norm(raw)*np.linalg.norm(q)))
    morgan=float(fingerprint_similarity(mol,Chem.MolFromSmiles(t.smiles)))
    struct=structure_error(profile(t.atoms,t.adjacency),profile(atoms,a))
    critic=float(_CRITIC.predict(atoms,np.asarray([a]),q,actual_q=raw[None])[0])
    feas=float(np.asarray(_MODEL.feasibility.number_of_violations([graph])).ravel()[0])
    delta=dict(raw_relative_l2=abs(l2-row["raw_relative_l2"]),graph_cosine=abs(cosine-row["graph_cosine"]),
               morgan_similarity=abs(morgan-row["morgan_similarity"]),structural_profile_error=abs(struct-row["structural_profile_error"]),
               critic_score=abs(critic-row["critic_score"]),violations=abs(feas-row["violations"]))
    assert max(delta.values())<2e-6,delta
    return dict(valid=True,**delta)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path);p.add_argument("--workers",type=int,default=4);a=p.parse_args()
    d=read_json_gz(a.output/"generation.json.gz");meta=d["metadata"];rows=d["rows"]
    source=Path(meta["source"]);pack=load_trusted_artifact((source/"proposal-packets.pkl").open("rb"))
    lookup={r["target_id"]:(p,t) for p,t,r in pack["tasks"]}
    initial={r["target_id"]:r for r in rows if r["method"]=="initial"}
    methods=set(r["method"] for r in rows)
    assert len(rows)==meta["queries"]*len(methods)
    assert len({(r["target_id"],r["method"]) for r in rows})==len(rows)
    for row in rows:
        p,t=lookup[row["target_id"]];a0=initial[row["target_id"]]["adjacency"]
        key=hashlib.sha256(np.asarray(p["atoms"],int).tobytes()+(np.asarray(a0,np.int8).tobytes() if a0 is not None else b"invalid")).hexdigest()
        assert row["start_hash"]==key
        assert row["target_smiles"]==t.smiles
        if row["method"]!="initial":assert row["evaluated"]<=meta["requested_budget"]
    t=time.perf_counter()
    from conditional_node_field_graph_generator.experiments.validate_molecular_condition_feedback import validate as worker_validate,init as worker_init
    with parallel_config(backend="loky",inner_max_num_threads=1):
        checks=Parallel(n_jobs=a.workers,batch_size=4,initializer=worker_init,initargs=(str(source),meta["critic"]))(
            delayed(worker_validate)(r,*lookup[r["target_id"]],str(source),meta["critic"]) for r in rows)
    report=dict(rows=len(rows),queries=meta["queries"],methods=sorted(methods),matched_start_hashes=True,
                actual_reference_nsppk_recomputed=True,actual_morgan_recomputed=True,true_structural_profile_error_recomputed=True,
                critic_score_recomputed=True,original_feasibility_recomputed=True,
                independent_valid=int(sum(x["valid"] for x in checks)),
                all_budget_caps=True,maximum_metric_differences={k:max(x[k] for x in checks if x["valid"]) for k in
                    ("raw_relative_l2","graph_cosine","morgan_similarity","structural_profile_error","critic_score","violations")},
                elapsed_seconds=time.perf_counter()-t)
    (a.output/"validation.json").write_text(json.dumps(report,indent=2)+"\n");print(report,flush=True)

if __name__=="__main__":main()
