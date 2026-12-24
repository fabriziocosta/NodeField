"""Parity and throughput on actual generated-style local rewires."""
import argparse,json,time
from pathlib import Path
import numpy as np
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.typed_reconstruction import graph_from_typed
from conditional_node_field_graph_generator.experiments.artificial_joint_set_reconstruction import encode_from_representation
from conditional_node_field_graph_generator.cached_node_encoding import CachedLocalNodeEncoder
from conditional_node_field_graph_generator.reencoding import RewireMoves,MoveContext,_connected

def run(data,out):
    data,out=Path(data),Path(out)
    rep=load_trusted_artifact(open(data/'representation.pkl','rb'));d=np.load(data/'classdev.npz')
    rng=np.random.default_rng(971);rows=[]
    for index in range(0,len(d['q']),4):
        n=d['n'][index];a=d['edge_types'][index,:n,:n].copy();labels=d['labels'][index,:n]
        # Actual local edit neighborhood, including relabeling and rewires.
        gs=[graph_from_typed(a,labels)]
        for move in RewireMoves(relabel_values=[1,2,3])(a,MoveContext(np.zeros(n),rng,96)):
            b=move._apply_known(a)
            if _connected(b):gs.append(graph_from_typed(b,labels))
        start=time.perf_counter();ref=np.asarray(encode_from_representation(rep,gs)).reshape(len(gs),n,-1);old=time.perf_counter()-start
        cached=CachedLocalNodeEncoder(rep);start=time.perf_counter();new=np.asarray(cached(gs));elapsed=time.perf_counter()-start
        np.testing.assert_array_equal(ref,new)
        rows.append(dict(graphs=len(gs),nodes=int(n),reference_seconds=old,cached_seconds=elapsed,**cached.stats()))
    s=dict(batches=len(rows),graphs=sum(r['graphs'] for r in rows),reference_seconds=sum(r['reference_seconds'] for r in rows),
           cached_seconds=sum(r['cached_seconds'] for r in rows),cache_hits=sum(r['cache_hits'] for r in rows),cache_misses=sum(r['cache_misses'] for r in rows),bitwise_equal=True,rows=rows)
    s['speedup']=s['reference_seconds']/s['cached_seconds'];out.write_text(json.dumps(s,indent=2)+'\n');print(s)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);a=p.parse_args();run(a.data,a.out)
