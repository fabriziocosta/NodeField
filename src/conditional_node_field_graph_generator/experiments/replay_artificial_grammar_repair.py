"""Replay cheap exact-grammar repair on measured component initializers."""
from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

from conditional_node_field_graph_generator.extensions.synthetic.grammar import ArtificialCondition,ArtificialGrammar,ERROR_NAMES
from conditional_node_field_graph_generator.extensions.demo.artificial_grammar_experiment import typed_graph,choose_grammar_initializer
from conditional_node_field_graph_generator.extensions.demo.artificial_grammar_moves import repair_grammar_graph,balance_ray_lengths
from conditional_node_field_graph_generator.extensions.demo.artificial_grammar_plots import graph_from_row


def append_balance(data):
    meta=data["metadata"];rows=data["rows"];checkers={}
    if meta["protocol"]!="grid":
        return data
    for source,method in (("component_directed","component_directed_balanced"),
                          ("component_grammar_only","component_rule_balanced")):
        if source not in meta["methods"] or method in meta["methods"]:
            continue
        balanced=[]
        for row in rows:
            if row["method"]!=source:
                continue
            c=ArtificialCondition.from_vector(row["condition"])
            if c not in checkers:checkers[c]=ArtificialGrammar(c)
            checker=checkers[c];g=graph_from_row(row)
            t=time.perf_counter()
            h,edits=balance_ray_lengths(g,checker)
            elapsed=time.perf_counter()-t
            e=checker.error(h)
            balanced.append(dict(row,method=method,exact_class=e.valid,error=e.total,
                errors=dict(zip(ERROR_NAMES,e.vector)),node_mse=None,seconds=row["seconds"]+elapsed,
                balancing_moves=edits,nodes=[[int(v),int(d["label"])] for v,d in h.nodes(data=True)],
                edges=[[int(u),int(v),int(d["label"])] for u,v,d in h.edges(data=True)]))
        meta["methods"].append(method)
        meta["posthoc_methods"][method]=(f"Optional exact-checker-certified terminal ray rebalancing after {source}. "
             "No additional NSPPK calls; node MSE not measured after the edit.")
        rows.extend(balanced)
    return data


def replay(data):
    """Add a measured structural-only arm without a trained model or embeddings."""
    meta=data["metadata"];rows=data["rows"]
    if "component_initial" not in meta["methods"]:
        raise ValueError("The archive must contain component initializers")
    if "component_grammar_only" in meta["methods"] or "adaptive_grammar" in meta["methods"]:
        return append_balance(data)
    expected=len(meta["classes"])*meta["draws"]
    if len(rows)!=expected*len(meta["methods"]):
        raise ValueError("Incomplete source study")
    checkers={};new=[]
    for row in rows:
        if row["method"]!="component_initial":continue
        c=ArtificialCondition.from_vector(row["condition"])
        if c not in checkers:checkers[c]=ArtificialGrammar(c)
        checker=checkers[c];g=graph_from_row(row)
        t=time.perf_counter()
        out,rep=repair_grammar_graph(g,checker,typed_graph,budget=meta["budget"],seed=meta["seed"]*1000+row["sample"])
        elapsed=time.perf_counter()-t
        e=checker.error(out)
        new.append(dict(row,method="component_grammar_only",exact_class=e.valid,error=e.total,
            errors=dict(zip(ERROR_NAMES,e.vector)),node_mse=None,seconds=elapsed,evaluated=rep.evaluated,
            physical_encodes=0,nodes=[[int(v),int(d["label"])] for v,d in out.nodes(data=True)],
            edges=[[int(u),int(v),int(d["label"])] for u,v,d in out.edges(data=True)]))
    assert len(new)==expected
    meta["base_methods"]=list(meta["methods"])
    meta["methods"].append("component_grammar_only")
    meta["posthoc_methods"]={"component_grammar_only":"Replay from identical archived component initializer, no NSPPK or target-embedding access; node MSE not measured."}
    rows.extend(new)
    if "component_directed" in meta["methods"]:
        # This is a pre-refinement gating policy, NOT taking the best result
        # after running all methods. Its decision sees only initial graphs.
        paired={}
        for row in rows:paired.setdefault(row["sample"],{})[row["method"]]=row
        gated=[]
        for sample,by_method in sorted(paired.items()):
            c=ArtificialCondition.from_vector(by_method["initial"]["condition"])
            checker=checkers[c]
            arm,_=choose_grammar_initializer(graph_from_row(by_method["initial"]),
                graph_from_row(by_method["projected_initial"]),graph_from_row(by_method["component_initial"]),
                checker,allow_projected_search="projected_directed" in by_method)
            chosen=by_method[arm]
            # The scaffold construction is a small extra fixed overhead
            # for this policy. Native ILP time is separate in run metadata.
            elapsed=chosen["seconds"]
            if arm!="component_initial":elapsed+=by_method["component_initial"]["seconds"]
            gated.append(dict(chosen,method="adaptive_grammar",selected_arm=arm,seconds=elapsed))
        assert len(gated)==expected
        meta["methods"].append("adaptive_grammar")
        meta["posthoc_methods"]["adaptive_grammar"]=("Deterministic pre-refinement gate based on exact initial grammar errors only; "
            "reuses the corresponding already-measured directed refinement or returns an exact initializer. "
            "Reported time is selected search plus scaffold construction, excludes the tiny gate check and shared native decode.")
        rows.extend(gated)
    return append_balance(data)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args()
    data=json.loads(gzip.decompress(a.input.read_bytes()) if a.input.suffix==".gz" else a.input.read_bytes())
    data=replay(data)
    raw=json.dumps(data,separators=(",",":")).encode()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_bytes(gzip.compress(raw,mtime=0) if a.output.suffix==".gz" else raw)


if __name__=="__main__":main()
