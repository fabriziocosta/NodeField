"""Does a structural decomposition separate distinct exact node roles?"""
from pathlib import Path
import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.spatial.distance import pdist
from nodefield import NodeField
from .abstract_anchor_refinement import _study_data


def _row_distances(a):
    a=csr_matrix(a).toarray() if hasattr(a,'toarray') else np.asarray(a)
    return pdist(a,'euclidean')


def _same_rooted_role(g,u,v):
    """Exact typed automorphism test, not just a WL hash comparison."""
    if g.nodes[u].get('label') != g.nodes[v].get('label'):
        return False
    if g.degree(u)!=g.degree(v):
        return False
    a,b=g.copy(),g.copy()
    nx.set_node_attributes(a,{i:i==u for i in g},'_root')
    nx.set_node_attributes(b,{i:i==v for i in g},'_root')
    return nx.is_isomorphic(a,b,
        node_match=lambda x,y:(x.get('label'),x['_root'])==(y.get('label'),y['_root']),
        edge_match=lambda x,y:x.get('label')==y.get('label'))


def compare_role_identifiability(reference_arm, arms, output, *, queries=None):
    """Only genuine unresolved non-automorphic node pairs count as ambiguity.

    A decomposition should not assign different features to automorphic node
    roles. Compare real raw feature counts and the final projected embeddings.
    All graphs are held-out; no information is used in fitting or generation.
    """
    _,_,_,_,refs=_study_data(reference_arm,train_limit=1)
    if queries is not None:refs=refs[:queries]
    models={name:NodeField.load(Path(path)/'model.pkl',device='cpu') for name,path in arms.items()}
    base=next(iter(models.values())).domain_adapter
    graphs=list(base.graphs(refs))
    raw_rows={name:m.domain_adapter.node_transformer.transform(graphs) for name,m in models.items()}
    projected_rows={name:m.domain_adapter.embeddings(graphs) for name,m in models.items()}
    rows=[]
    for query,g in enumerate(graphs):
        nodes=list(g);u,v=np.triu_indices(len(nodes),1)
        raw={name:_row_distances(values[query]) for name,values in raw_rows.items()}
        projected={name:_row_distances(values[query]) for name,values in projected_rows.items()}
        same_label=np.asarray([g.nodes[nodes[i]].get('label')==g.nodes[nodes[j]].get('label') for i,j in zip(u,v)])
        # Check every pair, including already-separated pairs, so we can
        # detect an accidental split of an automorphic node role.
        same=np.asarray([_same_rooted_role(g,nodes[i],nodes[j]) for i,j in zip(u,v)],dtype=bool)
        for name in models:
            rp=raw[name]>1e-8
            pp=projected[name]>1e-5
            distances=projected[name][~same]
            median=np.median(distances) if len(distances) else 0.
            rows.append(dict(query=query,variant=name,pairs=len(u),distinct_roles=int((~same).sum()),
                automorphic_pairs=int(same.sum()),raw_unresolved=int((~rp&~same).sum()),
                raw_unresolved_same_label=int((~rp&~same&same_label).sum()),
                projected_unresolved=int((~pp&~same).sum()),
                projected_near_ties=int((distances<.1*median).sum()) if median else len(distances),
                raw_split_automorphic=int((rp&same).sum()),
                projected_split_automorphic=int((pp&same).sum())))
    table=pd.DataFrame(rows);Path(output).parent.mkdir(parents=True,exist_ok=True);table.to_csv(output,index=False)
    return table
