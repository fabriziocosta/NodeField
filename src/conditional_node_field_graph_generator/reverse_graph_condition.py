"""Representation-independent learned graph/condition regression and support."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.sparse import issparse
from joblib.externals import cloudpickle

class GraphConditionPredictor:
    """Predict arbitrary multioutput condition from an actual graph embedding."""
    def __init__(self,embedding,model,condition_scale,condition_mean=None,metadata=None):
        self.embedding=embedding;self.model=model
        self.condition_scale=np.asarray(condition_scale,np.float64)
        if self.condition_scale.ndim!=1 or np.any(self.condition_scale<=0) or not np.isfinite(self.condition_scale).all():
            raise ValueError('Require one finite positive scale per condition coordinate')
        self.condition_mean=None if condition_mean is None else np.asarray(condition_mean,float)
        self.metadata={} if metadata is None else dict(metadata)

    def embed(self,graphs):
        fn=getattr(self.embedding,'transform',self.embedding)
        return fn(list(graphs))

    def predict_embeddings(self,embeddings):
        if not issparse(embeddings):
            embeddings=np.asarray(embeddings)
            if embeddings.ndim==1:embeddings=embeddings[None]
        p=np.asarray(self.model.predict(embeddings),float)
        if p.ndim==1:p=p[:,None] if len(self.condition_scale)==1 else p[None]
        if p.ndim!=2 or p.shape[1]!=len(self.condition_scale) or not np.isfinite(p).all():
            raise ValueError('Reverse model returned malformed condition predictions')
        return p

    def predict_graphs(self,graphs):return self.predict_embeddings(self.embed(graphs))

    def predict(self,graphs=None,*,embeddings=None):
        if (graphs is None)==(embeddings is None):raise ValueError('Supply graphs or embeddings, not both')
        return self.predict_embeddings(embeddings) if embeddings is not None else self.predict_graphs(graphs)

    def condition_error(self,prediction,condition,weights=None):
        pred=np.asarray(prediction,float);q=np.asarray(condition,float)
        if q.ndim==1:q=np.broadcast_to(q,pred.shape)
        if pred.shape!=q.shape or pred.shape[-1]!=len(self.condition_scale):raise ValueError('Condition shape mismatch')
        err=((pred-q)/self.condition_scale)**2
        if weights is None:return err.mean(-1)
        w=np.asarray(weights,float)
        if w.shape!=self.condition_scale.shape or np.any(w<0) or not np.isfinite(w).all() or not w.any():raise ValueError('Invalid reverse weights')
        return err@(w/w.sum())

    def score_candidates(self,graphs,condition,*,actual_descriptor=None,weights=None):
        p=self.predict_embeddings(actual_descriptor) if actual_descriptor is not None else self.predict_graphs(graphs)
        return self.condition_error(p,condition,weights)

    def predict_batch(self,batch,*,use_preencoded=False):
        """Direct adapter for CandidateFeedbackBatch -> nonnegative scalar.

        Sharing a cached descriptor requires explicit confirmation of the
        fitted graph embedding schema (not any same-dimensional representation).
        """
        return self.score_candidates(batch.graphs,batch.condition,actual_descriptor=batch.actual_descriptor if use_preencoded else None)

    def feedback_term(self,condition,weight=1.,scale=1.,name='learned_reverse_condition',use_preencoded=False):
        from conditional_node_field_graph_generator.condition_feedback import ScalarErrorFeedback
        # By default re-embed to guarantee our fitted descriptor schema; callers
        # may explicitly share a previously computed matching raw descriptor.
        def pred(batch):
            return self.score_candidates(batch.graphs,condition,
                actual_descriptor=batch.actual_descriptor if use_preencoded else None)
        return ScalarErrorFeedback(pred,weight=float(weight),scale=float(scale),name=name)

    def vector_feedback_term(self,condition,weight=1.,weights=None,name='learned_reverse_vector',use_preencoded=False):
        """Coordinate-resolved vector term; equivalent to normalized MSE."""
        return ReverseVectorFeedback(self,np.asarray(condition,float),float(weight),weights,name,use_preencoded)

    def save(self,path):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
        with tmp.open('wb') as f:cloudpickle.dump(self,f)
        tmp.replace(path)


def load_predictor(path):
    from .artifact_io import load_trusted_artifact
    with Path(path).open('rb') as f:return load_trusted_artifact(f)


@dataclass(frozen=True)
class ReverseVectorFeedback:
    """Predict each condition coordinate and compare directly in its scale."""
    predictor: GraphConditionPredictor
    condition: np.ndarray
    weight: float=1.
    coordinate_weights: np.ndarray | None=None
    name: str='learned_reverse_vector'
    use_preencoded: bool=False

    @property
    def target(self):return self.condition/self.predictor.condition_scale

    @property
    def weights(self):
        w=np.ones(len(self.condition),float) if self.coordinate_weights is None else np.asarray(self.coordinate_weights,float)
        if w.shape!=self.condition.shape or not np.isfinite(w).all() or np.any(w<0) or not w.any():raise ValueError('Invalid condition coordinate weights')
        return self.weight*w/w.sum()

    def encode(self,batch):
        p=self.predictor.predict_embeddings(batch.actual_descriptor) if self.use_preencoded else self.predictor.predict_graphs(batch.graphs)
        return p/self.predictor.condition_scale


class ReverseCompatibilitySupport:
    """Separate contrastive support model, never a true-condition regressor."""
    def __init__(self,embedding,feature_adapter,model,metadata=None):
        self.embedding=embedding;self.feature_adapter=feature_adapter;self.model=model;self.metadata=metadata or {}

    def predict_support(self,graphs=None,condition=None,*,embeddings=None):
        if (graphs is None)==(embeddings is None):raise ValueError('Supply graphs or embeddings, not both')
        x=self.embedding.transform(graphs) if embeddings is None else embeddings
        f=self.feature_adapter.transform(x,condition)
        p=np.asarray(self.model.predict_proba(f),float)[:,1]
        return np.clip(p,1e-6,1-1e-6)

    def score_candidates(self,graphs,condition,*,actual_descriptor=None):
        p=self.predict_support(graphs,condition) if actual_descriptor is None else self.predict_support(condition=condition,embeddings=actual_descriptor)
        return -np.log(p)

    def feedback_term(self,condition,weight=1.,scale=1.,name='learned_pair_support',use_preencoded=False):
        from conditional_node_field_graph_generator.condition_feedback import ScalarErrorFeedback
        def pred(batch):return self.score_candidates(batch.graphs,condition,actual_descriptor=batch.actual_descriptor if use_preencoded else None)
        return ScalarErrorFeedback(pred,weight=float(weight),scale=float(scale),name=name)
