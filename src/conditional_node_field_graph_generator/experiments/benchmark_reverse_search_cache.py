"""Fixed-start parity and actual end-to-end local reverse search timing."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.experiments.artificial_joint_set_generator import load_models
from conditional_node_field_graph_generator.joint_generation import predict_joint_packets
from conditional_node_field_graph_generator.typed_reconstruction import graph_from_typed, typed_prior_search
from conditional_node_field_graph_generator.experiments.artificial_joint_set_reconstruction import encode_from_representation
from conditional_node_field_graph_generator.experiments.artificial_reverse_reconstruction import load_node_estimators,mean_node_map
from conditional_node_field_graph_generator.cached_node_encoding import CachedLocalNodeEncoder
from conditional_node_field_graph_generator.condition_feedback import CandidateFeedbackBatch,ConditionFeedback,PredictedConditionFeedback
from conditional_node_field_graph_generator.deepsets_cache import CachedDeepSetsInference
from conditional_node_field_graph_generator.extensions.synthetic.grammar import ArtificialCondition
from conditional_node_field_graph_generator.reencoding import RewireMoves,MoveContext,_connected

def run(data,out):
    data,out=Path(data),Path(out);torch.set_num_threads(1);rep=load_trusted_artifact(open(data/'representation.pkl','rb'))
    net,head=load_models(data/'models_whole',variant='joint_matched',head_variant='generic_head_matched_adapted')
    rows=[r for r in json.loads((data/'reverse_classdev/generation.json').read_text())['rows'] if r['method']=='initial' and r['draw']==0]
    rows=sorted(rows,key=lambda r:r['condition']);rows=rows[::2]
    q=np.array([r['condition'][:4] for r in rows],np.float32);n=[len(r['nodes']) for r in rows];e=[len(r['edges']) for r in rows]
    # Generate all classdev packets then extract matching q, reproducing
    # batching and seed of the original starting proposals.
    allq=np.unique(np.load(data/'classdev.npz')['q'],axis=0);cs=[ArtificialCondition.from_vector(s) for s in allq]
    packets=predict_joint_packets(net.set_model,head,allq,[c.node_count for c in cs],[c.edge_count for c in cs],condition_scale=net.q_scale,draw_seed=914)
    pk={tuple(c):p for c,p in zip(allq,packets)}
    models=load_node_estimators(sorted((data/'node_set_condition').glob('estimator_*.pt')));f=mean_node_map(models)
    deep=load_node_estimators([data/'node_set_condition_deepsets'/'estimator_914.pt'])[0]
    metrics=[];model_times=[]
    for row,q0,N,E in zip(rows,q,n,e):
        p=pk[tuple(q0)];labels=np.array([v for _,v in row['nodes']]);a=np.zeros((N,N),np.int8)
        for i,j,k in row['edges']:a[i,j]=a[j,i]=k+1
        z=p['z'];prob=p['prob'];degree=p['degree']
        @torch.no_grad()
        def pred(b):
            x=torch.as_tensor(b.extras['node_embeddings'],dtype=torch.float32);m=torch.ones(x.shape[:2],dtype=torch.bool)
            return f(x,m).numpy()
        feedback=ConditionFeedback([PredictedConditionFeedback(q0,pred,models[0].q_std.numpy(),.03)])
        results=[]
        for use_cache in (False,True):
            cache=CachedLocalNodeEncoder(rep) if use_cache else None
            def encode(batch):
                gs=[graph_from_typed(b,labels) for b in batch]
                x=np.asarray(cache(gs) if cache else encode_from_representation(rep,gs),dtype=float).reshape(len(batch),N,-1)
                return x,feedback.encode(CandidateFeedbackBatch(q0,gs,batch,labels,extras={'node_embeddings':x}))
            t=time.perf_counter();result=typed_prior_search(a,z,encode,labels,prob,degree,96,int(row['seed']),.005,feedback=feedback);elapsed=time.perf_counter()-t
            results.append((result,elapsed,cache.stats() if cache else {}))
        x,y=results
        np.testing.assert_array_equal(x[0].adjacency,y[0].adjacency)
        np.testing.assert_allclose(x[0].final_loss,y[0].final_loss,atol=1e-10,rtol=0)
        metrics.append(dict(condition=q0.tolist(),nodes=N,reference_seconds=x[1],cached_seconds=y[1],evaluated=x[0].evaluated,**y[2]))
        # Model-only timing at fixed actual generic edit neighborhoods.
        gs=[graph_from_typed(a,labels)];rng=np.random.default_rng(918)
        for move in RewireMoves(relabel_values=[1,2,3])(a,MoveContext(np.zeros(N),rng,96)):
            b=move._apply_known(a)
            if _connected(b):gs.append(graph_from_typed(b,labels))
        nodes=torch.as_tensor(np.asarray(CachedLocalNodeEncoder(rep)(gs)),dtype=torch.float32);mask=torch.ones(nodes.shape[:2],dtype=torch.bool)
        with torch.no_grad():
            tt=time.perf_counter();p0=f(nodes,mask);attention=time.perf_counter()-tt
            tt=time.perf_counter();p1=deep(nodes,mask);deep_time=time.perf_counter()-tt
            cc=CachedDeepSetsInference(deep);tt=time.perf_counter();p2=cc(nodes,mask);cached_time=time.perf_counter()-tt
            torch.testing.assert_close(p1,p2,atol=2e-6,rtol=2e-6)
        model_times.append(dict(graphs=len(gs),nodes=N,attention_seconds=attention,deepsets_seconds=deep_time,deepsets_cached_seconds=cached_time,
                                max_difference=float((p1-p2).abs().max()),cache_hits=cc.hits,cache_misses=cc.misses))
    s=dict(search_queries=len(metrics),identical_final_adjacencies=True,identical_objective=True,reference_seconds=sum(r['reference_seconds'] for r in metrics),
           cached_seconds=sum(r['cached_seconds'] for r in metrics),search=metrics,model=model_times)
    s['search_speedup']=s['reference_seconds']/s['cached_seconds']
    s['model_attention_seconds']=sum(r['attention_seconds'] for r in model_times);s['model_deepsets_seconds']=sum(r['deepsets_seconds'] for r in model_times)
    s['model_cached_deepsets_seconds']=sum(r['deepsets_cached_seconds'] for r in model_times)
    out.write_text(json.dumps(s,indent=2)+'\n');print({k:v for k,v in s.items() if k not in ('search','model')})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);a=p.parse_args();run(a.data,a.out)
