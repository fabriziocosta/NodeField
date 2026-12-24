"""Independent grammar membership and measured parameter error for joint proposals."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
from conditional_node_field_graph_generator.extensions.synthetic.grammar import ArtificialCondition,ArtificialGrammar,ERROR_NAMES
from conditional_node_field_graph_generator.extensions.demo.artificial_parameter_control import realized_parameters,PARAMETERS,parameter_summary


def graph_from_arrays(labels,adj,edge_types=None):
    """Use predicted typed edges when given; otherwise use endpoint motif type.

    edge_types uses 0 for absent and categorical 1..3 for original raw types 0..2.
    Deriving an edge type from visible endpoint labels is a semantic convention,
    not a topology repair; report this distinction in reconstruction comparisons.
    """
    if adj is None:return None
    labels=np.asarray(labels,dtype=int);a=np.asarray(adj);g=nx.Graph()
    g.add_nodes_from((i,{'label':int(v)}) for i,v in enumerate(labels))
    if a.shape!=(len(labels),len(labels)):raise ValueError('Invalid adjacency shape')
    for i,j in zip(*np.where(np.triu(a,1))):
        edge=int(edge_types[i,j])-1 if edge_types is not None else int(max(labels[i]//3,labels[j]//3))
        g.add_edge(int(i),int(j),label=edge)
    return g


def score_graph(q,g):
    """One independent full grammar error plus four parameter discrepancies.

    Undefined motifs remain unmeasurable, exact=False. Do not convert their
    errors to zero or omit them from exact/coverage denominators.
    """
    c=ArtificialCondition.from_vector(q);err=ArtificialGrammar(c).error(g);real=realized_parameters(g)
    out=dict(exact_class=bool(err.valid),grammar_error=int(err.total),graph_errors=dict(zip(ERROR_NAMES,map(int,err.vector))),parameters={})
    for name,requested in zip(PARAMETERS,c.vector[:4]):
        value=real[name];measured=value is not None
        lengths=real['arm_lengths'] if name=='ray_length' else None
        if not measured:abs_err=None;exact=False
        elif name=='ray_length':abs_err=float(np.mean([abs(x-requested) for x in lengths]));exact=all(x==requested for x in lengths)
        else:abs_err=float(abs(value-requested));exact=value==requested
        out['parameters'][name]=dict(requested=int(requested),realized=value,measurable=bool(measured),absolute_error=abs_err,exact=bool(exact),arm_lengths=lengths)
    if out['exact_class']:
        assert all(v['measurable'] and v['exact'] for v in out['parameters'].values())
    return out


def flatten_parameter_records(records):
    """Adapt scored reconstruction records to existing Notebook07 summaries."""
    output=[]
    for i,r in enumerate(records):
        for name,p in r['parameters'].items():
            output.append(dict(archive=r.get('archive','joint_set'),study=r.get('study','wide'),method=r['method'],seed=r.get('seed',211),heldout=r['heldout'],sample=r.get('sample',i),condition_key=str(tuple(r.get('condition',[]))),parameter=name,exact_class=r['exact_class'],**p))
    frame=pd.DataFrame(output);return frame,parameter_summary(frame)


def validate_artificial_data(path):
    path=Path(path);m=json.loads((path/'metadata.json').read_text());train_classes={tuple(q) for q in m['train_classes']};held={tuple(q) for q in m['heldout_classes']};assert not train_classes&held
    report={}
    for split in ('training','dev','seen','heldout'):
        d=np.load(path/f'{split}.npz');assert np.isfinite(d['x']).all();assert set(map(tuple,d['q']))==(held if split=='heldout' else train_classes)
        assert np.array_equal(d['n'],d['mask'].sum(1));assert np.array_equal(d['e'],d['adj'].sum((1,2))//2);assert np.array_equal(d['adj']>0,d['edge_types']>0)
        for i,n in enumerate(d['n']):
            s=score_graph(d['q'][i],graph_from_arrays(d['labels'][i,:n],d['adj'][i,:n,:n],d['edge_types'][i,:n,:n]))
            assert s['exact_class'],(split,i,s)
        report[split]=dict(graphs=len(d['q']),classes=len(set(map(tuple,d['q']))),all_exact=True,min_nodes=int(d['n'].min()),max_nodes=int(d['n'].max()))
    (path/'validation.json').write_text(json.dumps(report,indent=2)+'\n');return report

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('path',type=Path);a=p.parse_args();print(validate_artificial_data(a.path))
