"""Make a fixed, fresh scaffold-disjoint molecular query manifest."""
from __future__ import annotations
import argparse
from pathlib import Path
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import read_json_gz,write_json_gz,scaffold_group,parse_case,executor_map
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_ablations import choose_challenge

def run(cohort,exclusions,output,targets,workers,seed):
    manifest=read_json_gz(cohort)
    excluded=list(manifest["targets"])
    for file in exclusions:excluded.extend(read_json_gz(file)["metadata"]["targets"])
    excluded=list(dict.fromkeys(excluded))
    design={**manifest,"targets":excluded}
    query=choose_challenge(design,targets,seed,workers)
    out={**manifest,"targets":[c.smiles for c in query],"exclusion_targets":excluded,"challenge_seed":seed}
    old=set(executor_map(scaffold_group,executor_map(parse_case,excluded,workers),workers))
    assert not old&set(executor_map(scaffold_group,query,workers))
    write_json_gz(output,out)
    print(f"Prepared {len(query)} fresh query scaffolds; excluded {len(excluded)} earlier queries")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort",type=Path,default=Path(".artifacts/molecular_nsppk_conditioning/cohort.json.gz"))
    p.add_argument("--exclusions",type=Path,nargs="+",default=[Path(".artifacts/molecular_nsppk_ablations/challenge.json.gz"),Path(".artifacts/molecular_nsppk_proposals/proposal-challenge.json.gz")])
    p.add_argument("--output",type=Path,default=Path(".artifacts/molecular_fresh_challenge_48.json.gz"))
    p.add_argument("--targets",type=int,default=48);p.add_argument("--workers",type=int,default=8)
    p.add_argument("--seed",type=int,default=20261226)
    a=p.parse_args();run(a.cohort,a.exclusions,a.output,a.targets,a.workers,a.seed)
