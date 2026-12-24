"""Cache fitted RBF support transforms/norms for repeated graph search.

This is an optional execution adapter for a fixed, trained sklearn KRR
predictor, not a different learned model. It preserves the original float64
pair-distance accumulation and float32 RBF/dual prediction semantics.
"""
from __future__ import annotations
import argparse,time,json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix,issparse,load_npz,vstack
from sklearn.utils.extmath import row_norms,safe_sparse_dot
from threadpoolctl import threadpool_limits
from conditional_node_field_graph_generator.nsppk_graph_embedding import load_predictor,GraphConditionPredictor


class CachedRBFModel:
    def __init__(self,pipeline):
        # DescriptorView -> fitted TransformedTargetRegressor(KernelRidge RBF)
        self.view=pipeline.steps[0][1];reg=pipeline.steps[-1][1]
        k=reg.regressor_
        if k.kernel!='rbf':raise ValueError('Cached adapter requires fitted RBF KRR')
        self.gamma=float(k.gamma);self.dual_coef=np.asarray(k.dual_coef_);self.inverse=reg.transformer_
        support=csr_matrix(k.X_fit_,dtype=np.float64);self.support_norm2=row_norms(support,squared=True)
        self.support_transpose=support.T.tocsr();self.kernel_dtype=k.X_fit_.dtype

    def predict(self,x):
        z=csr_matrix(self.view.transform(x),dtype=np.float64)
        # sklearn's float32 RBF upcasts distance arithmetic and casts squared
        # distances back to float32 before exponentiation; preserve sequence.
        d=-2*safe_sparse_dot(z,self.support_transpose,dense_output=True)
        d+=row_norms(z,squared=True)[:,None];d+=self.support_norm2[None,:]
        k=d.astype(self.kernel_dtype,copy=False);np.maximum(k,0,out=k);k*=-self.gamma;np.exp(k,out=k)
        y=k@self.dual_coef
        return self.inverse.inverse_transform(y)


def build(path,workers=1):
    path=Path(path);p=load_predictor(path/'model.pkl');cached=GraphConditionPredictor(p.embedding,CachedRBFModel(p.model),p.condition_scale,p.condition_mean,{**p.metadata,'execution_adapter':'cached RBF support transpose and norms; original kernel coefficients'})
    parts=[load_npz(path/f'{s}-embeddings.npz') for s in ('dev','seen','heldout','fresh') if (path/f'{s}-embeddings.npz').exists()]
    x=vstack(parts,format='csr');t=time.perf_counter();maxdiff=0.;n_equal=0;n=0
    with threadpool_limits(limits=workers):
        for i in range(0,x.shape[0],32):
            a=p.predict_embeddings(x[i:i+32]);b=cached.predict_embeddings(x[i:i+32]);d=np.abs(a-b);maxdiff=max(maxdiff,float(d.max()));n_equal+=int((d==0).sum());n+=d.size
        results={}
        for batch in (1,8,32,96):
            z=x[:batch];p.predict_embeddings(z);cached.predict_embeddings(z)
            timings={}
            for m in ('reference','cached'):
                predictor=p if m=='reference' else cached;start=time.perf_counter()
                for _ in range(10):predictor.predict_embeddings(z)
                timings[m]=100*(time.perf_counter()-start)
            results[str(batch)]={**timings,'speedup':timings['reference']/timings['cached']}
    assert maxdiff<=1e-4,maxdiff
    cached.save(path/'model_cached.pkl')
    r=dict(graphs=x.shape[0],coordinate_values=n,exact_values=n_equal,max_abs_difference=maxdiff,all_exact=n_equal==n,workers=workers,batch_latency_ms=results,seconds=time.perf_counter()-t)
    (path/'cached-rbf-summary.json').write_text(json.dumps(r,indent=2)+'\n');print(r,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('path',type=Path);p.add_argument('--workers',type=int,default=1);a=p.parse_args();build(a.path,a.workers)
