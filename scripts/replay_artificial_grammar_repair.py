"""Replay cheap exact-grammar repair on measured component initializers."""
from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

from conditional_node_field_graph_generator.extensions.synthetic.grammar import ArtificialCondition,ArtificialGrammar,ERROR_NAMES
from conditional_node_field_graph_generator.extensions.demo.artificial_grammar_experiment import typed_graph
from conditional_node_field_graph_generator.extensions.demo.artificial_grammar_moves import repair_grammar_graph
from conditional_node_field_graph_generator.extensions.demo.artificial_grammar_plots import graph_from_row


def replay(data):
    """Add a measured structural-only arm without a trained model or embeddings."""
    meta=data["metadata"];rows=data["rows"]
    if "component_initial" not in meta["methods"]:
        raise ValueError("The archive must contain component initializers")
    if "component_grammar_only" in meta["methods"]:
        return data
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
    return data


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
