"""Generic learned reconstruction for artificial composition graphs.

Only the explicit condition-derived N/E and learned node/edge/degree outputs
are supplied. No cycle/path/star rules, checker, role metadata, target graph,
component scaffold or grammar repair is consulted during reconstruction.
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
from collections import Counter
import numpy as np
import networkx as nx
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.optimize import milp,Bounds,LinearConstraint
from conditional_node_field_graph_generator.direct_graph_decoder import connected_probability_initialization
from conditional_node_field_graph_generator.reencoding import reencode_adjacency
from conditional_node_field_graph_generator.condition_feedback import CandidateFeedbackBatch,ConditionFeedback,ScalarErrorFeedback
from conditional_node_field_graph_generator.extensions.synthetic.grammar import ArtificialCondition,ArtificialGrammar,ERROR_NAMES
from conditional_node_field_graph_generator.extensions.demo.artificial_parameter_control import realized_parameters,PARAMETERS


def solve_generic(prob,degree,e,time_limit=2.,degree_weight=.5,typed=True,*,pair_groups=None,pair_counts=None):
    """Connected fixed-count typed graph selected from learned probabilities."""
    prob=np.asarray(prob,float);n=len(prob);i,j=np.triu_indices(n,1);m=len(i)
    if prob.shape!=(n,n,4):raise ValueError("Expected dense four-class typed probabilities")
    p=.5*(prob[i,j]+prob[j,i]);best=1+p[:,1:].argmax(1)
    edge_p=1-p[:,0];degree=np.clip(np.asarray(degree,float),1,n-1)
    # Learned existence and most likely label both contribute to cost.
    odds=np.log(np.maximum(p[np.arange(m),best] if typed else edge_p,1e-8))-np.log(np.maximum(p[:,0],1e-8))
    if not typed:best=np.ones_like(best)
    cost=np.r_[-odds,np.full(n,degree_weight)]
    rows=[]
    def add(idx,val,lo,hi):rows.append((np.asarray(idx,int),np.asarray(val,float),lo,hi))
    for v in range(n):
        near=np.flatnonzero((i==v)|(j==v))
        add(near,np.ones(len(near)),1,np.inf)
        add(np.r_[near,m+v],np.r_[np.ones(len(near)),-1.],-np.inf,degree[v])
        add(np.r_[near,m+v],np.r_[np.ones(len(near)),1.],degree[v],np.inf)
    add(np.arange(m),np.ones(m),e,e)
    if pair_counts is not None:
        groups=np.asarray(pair_groups,int)
        if groups.shape!=(n,):raise ValueError("Pair inventory requires a group per vertex")
        left=np.minimum(groups[i],groups[j]);right=np.maximum(groups[i],groups[j])
        if sum(pair_counts.values())!=e:raise ValueError("Pair inventory must sum to requested edge count")
        for (u,v),count in pair_counts.items():
            ix=np.flatnonzero((left==u)&(right==v))
            add(ix,np.ones(len(ix)),count,count)
    t=time.perf_counter();calls=0
    import warnings
    for _ in range(12):
        remaining=time_limit-(time.perf_counter()-t)
        if remaining<=0:break
        lengths=[len(r[0]) for r in rows]
        mat=coo_matrix((np.concatenate([r[1] for r in rows]),(np.repeat(np.arange(len(rows)),lengths),np.concatenate([r[0] for r in rows]))),shape=(len(rows),m+n)).tocsr()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore",message="Unrecognized options detected")
            res=milp(cost,integrality=np.r_[np.ones(m),np.zeros(n)],bounds=Bounds(np.zeros(m+n),np.r_[np.ones(m),np.full(n,n)]),
                     constraints=LinearConstraint(mat,[r[2] for r in rows],[r[3] for r in rows]),
                     options=dict(time_limit=remaining,threads=1,mip_rel_gap=.01))
        calls+=1
        if res.x is None or np.max(np.abs(res.x[:m]-np.rint(res.x[:m])))>1e-5:break
        a=np.zeros((n,n),np.int8);a[i,j]=np.rint(res.x[:m]).astype(np.int8)*best;a[j,i]=a[i,j]
        k,l=connected_components(a>0,directed=False)
        if k==1 and np.count_nonzero(a[i,j])==e:return a,dict(milp_calls=calls,fallback=False)
        for c in range(k):
            cut=np.flatnonzero((l[i]==c)^(l[j]==c));add(cut,np.ones(len(cut)),1,np.inf)
    # Generic edge-only connected initialization, not a grammar construction.
    matrix=np.zeros((n,n));matrix[i,j]=matrix[j,i]=edge_p
    a=connected_probability_initialization(matrix,int(e)).astype(np.int8)
    a[i,j]*=best.astype(np.int8);a[j,i]=a[i,j]
    return a,dict(milp_calls=calls,fallback=True)


def graph_from_typed(a,labels,endpoint_types=False):
    g=nx.Graph();g.add_nodes_from((i,{"label":int(x)}) for i,x in enumerate(labels))
    g.add_edges_from((int(u),int(v),{"label":int(max(labels[u]//3,labels[v]//3)) if endpoint_types else int(a[u,v]-1)}) for u,v in zip(*np.where(np.triu(a,1)>0)))
    return g


class CriticRankedMoves:
    """Generic move oversampling + learned condition ranking, no grammar."""
    def __init__(self,critic,labels,q,factor=4,exploration=.25,prob=None,degree=None,prior_weight=0.,critic_weight=1.):
        from conditional_node_field_graph_generator.reencoding import RewireMoves
        self.critic=critic;self.labels=labels;self.q=q;self.factor=factor;self.exploration=exploration
        self.base=RewireMoves(relabel_values=[1,2,3]);self.scored=0;self.generated=0
        self.prob=prob;self.degree=degree;self.prior_weight=prior_weight;self.critic_weight=critic_weight
    def __call__(self,a,ctx):
        from conditional_node_field_graph_generator.reencoding import MoveContext,_connected
        import math
        wider=MoveContext(ctx.node_errors,ctx.rng,ctx.limit*self.factor,ctx.edge_probability)
        moves=[];candidate=[];seen=set()
        for move in self.base(a,wider):
            self.generated+=1
            b=move._apply_known(a)
            key=b.tobytes()
            if key in seen:continue
            seen.add(key)
            if not _connected(b):continue
            moves.append(move);candidate.append(b)
        if not moves:return
        batch=np.asarray(candidate);self.scored+=len(batch)
        pred=np.asarray(self.critic.predict(self.labels,batch>0,self.q,edge_types=batch),float)*self.critic_weight
        if self.prior_weight and self.prob is not None:
            i,j=np.triu_indices(len(a),1);e=max(1,np.count_nonzero(a[i,j]))
            p=np.clip(.5*(self.prob[i,j]+self.prob[j,i]),1e-8,1.)
            labels=batch[:,i,j].astype(int)
            nll=-np.log(p[np.arange(len(i))[None,:],labels]).sum(1)/e
            degree=np.clip(np.asarray(self.degree,float),1,len(a)-1)
            deg=.5*np.abs((batch>0).sum(-1)-degree[None]).sum(1)/e
            pred+=self.prior_weight*(nll+deg)
        random=ctx.rng.permutation(len(moves))
        ranked=random[np.argsort(np.asarray(pred)[random],kind="stable")]
        used=set();uniform=iter(random.tolist());good=iter(ranked.tolist())
        for i in range(min(ctx.limit,len(moves))):
            explore=math.floor((i+1)*self.exploration)>math.floor(i*self.exploration)
            stream=uniform if explore else good
            k=next((j for j in stream if j not in used),None)
            if k is None:k=next((j for j in (good if explore else uniform) if j not in used),None)
            if k is None:break
            used.add(k);yield moves[k]


def typed_prior_search(a,z,encode,labels,prob,degree,budget,seed,weight,critic_weight=0.,moves=None,feedback=None,validity=None,embedding_weight=1.):
    """Generic learned plausibility regularizer, never the grammar error.

    Add the negative log probability of actual typed edges/nonedges from the
    frozen conditional head plus its soft degree discrepancy. Normalize
    per requested edge. The head's score is defined on the original slots,
    including same-label node reassignment alternatives.
    """
    from conditional_node_field_graph_generator.reencoding import (
        EmbeddingObjective, ObjectiveEvaluation, ScoredState, SearchConfig,
        GraphReencoder, GraphConstraints, RewireMoves)
    n=len(a);i,j=np.triu_indices(n,1);e=max(1,np.count_nonzero(a[i,j]))
    p=np.clip(.5*(prob[i,j]+prob[j,i]),1e-8,1.)
    logp=-np.log(p);di=np.clip(np.asarray(degree,float),1,n-1)
    class LearnedPriorObjective(EmbeddingObjective):
        def evaluate(self,matrices):
            def add_prior(state):
                if state is None:return None
                adj=state.adjacency;typed=adj[i,j].astype(int)
                prior=float(logp[np.arange(len(i)),typed].sum()/e+
                            .5*np.abs((adj>0).sum(1)-di).sum()/e)
                return ScoredState(adj,state.loss+(embedding_weight-1.)*state.components["embedding_mse"]+weight*prior,state.node_errors,
                                   dict(state.components,learned_typed_prior=prior))
            return [ObjectiveEvaluation(add_prior(x.original),add_prior(x.aligned))
                    for x in super().evaluate(matrices)]
    objective=LearnedPriorObjective(z,encode,allow_node_reassignment=True,reassignment_groups=labels,
        **(feedback.search_kwargs() if feedback is not None else (dict(condition_target=np.zeros(1),condition_weight=critic_weight) if critic_weight else {})))
    constraints=GraphConstraints(a,preserve_edge_labels=False,validity=validity)
    config=SearchConfig(max_evaluations=budget,max_iterations=20,beam_width=2,batch_size=32,
                        neighbors_per_state=32,seed=seed,target_loss=None)
    return GraphReencoder(objective,moves=moves if moves is not None else RewireMoves(relabel_values=[1,2,3]),config=config).search(a,constraints=constraints)


def evaluate_packet(packet,condition,budget,seed,encode_graphs,method_prefix="joint",project_counts=False,endpoint_types=False,prior_weight=0.,critic=None,critic_weight=0.,screen_factor=0):
    z=np.asarray(packet["z"])[:condition.node_count]
    labels_prob=np.asarray(packet.get("atom_prob",packet.get("node_prob")))[:len(z)]
    labels=labels_prob.argmax(-1)
    if project_counts:
        from conditional_node_field_graph_generator.extensions.demo.artificial_grammar_experiment import project_labels
        labels=project_labels(labels_prob,np.arange(labels_prob.shape[-1]),condition)
    prob=np.asarray(packet["prob"])[:len(z),:len(z)]
    degree=np.asarray(packet["degree"])[:len(z)]
    t=time.perf_counter();a,diag=solve_generic(prob,degree,condition.edge_count,typed=not endpoint_types)
    init_seconds=time.perf_counter()-t
    check=ArtificialGrammar(condition)
    rows=[]
    q=np.asarray(condition.vector[:4],float)
    feedback=None
    if critic is not None:
        # The same composable scalar feedback protocol used by the molecular
        # direct/critic/hybrid objective. The critic sees candidate graphs and
        # supplied q, not a reference graph. Explicit known-checker diagnostic
        # can use the identical interface without being called learned.
        feedback=ConditionFeedback([ScalarErrorFeedback(
            lambda b:np.maximum(np.asarray(critic.predict_graphs(b.graphs,b.condition),float),0.),
            weight=critic_weight,name="condition_compatibility")])
    def encode(batch):
        graphs=[graph_from_typed(x,labels,endpoint_types) for x in batch]
        nodes=np.asarray(encode_graphs(graphs),dtype=float).reshape(len(batch),len(labels),-1)
        if feedback is None:return nodes
        return nodes,feedback.encode(CandidateFeedbackBatch(q,graphs,batch,labels))
    def record(a,method,seconds,evaluated,objective=None):
        g=graph_from_typed(a,labels,endpoint_types);err=check.error(g);actual=realized_parameters(g)
        rows.append(dict(method=method_prefix+"_"+method,condition=list(condition.vector),exact_class=bool(err.valid),
            error=float(err.total),errors=dict(zip(ERROR_NAMES,map(float,err.vector))),
            valid_graph=bool(nx.is_connected(g) and len(g)==condition.node_count and g.number_of_edges()==condition.edge_count),
            motif_counts_correct=tuple(np.bincount(labels//3,minlength=3))==condition.component_counts,
            node_mse=objective,seconds=seconds,evaluated=evaluated,physical_encodes=evaluated,
            nodes=[[int(v),int(d["label"])] for v,d in g.nodes(data=True)],
            edges=[[int(u),int(v),int(d["label"])] for u,v,d in g.edges(data=True)],realized=actual,**diag))
    record(a,"initial",init_seconds,0)
    if budget:
        t=time.perf_counter()
        screened_moves=CriticRankedMoves(critic,labels,np.asarray(condition.vector[:4],float),factor=screen_factor,prob=prob,degree=degree,prior_weight=prior_weight,critic_weight=critic_weight) if screen_factor else None
        if prior_weight:
            if endpoint_types:raise ValueError("Learned typed prior needs native typed edges")
            rep=typed_prior_search(a,z,encode,labels,prob,degree,budget,seed,prior_weight,critic_weight,moves=screened_moves,feedback=feedback)
        else:
            rep=reencode_adjacency(a,z,encode,allow_node_reassignment=True,reassignment_groups=labels,
                preserve_edge_labels=False,edge_label_values=([1] if endpoint_types else [1,2,3]),max_evaluations=budget,max_iterations=20,
                beam_width=2,batch_size=32,neighbors_per_state=32,seed=seed,target_loss=None,
                moves=screened_moves,
                **(feedback.search_kwargs() if feedback is not None else {}))
        rows[0]["node_mse"]=float(rep.initial_components["embedding_mse"])
        record(rep.adjacency,"node_search",init_seconds+time.perf_counter()-t,rep.evaluated,float(rep.final_components["embedding_mse"]))
        rows[-1]["cheap_scorer_calls"]=screened_moves.scored if screened_moves is not None else 0
        rows[-1]["cheap_proposed"]=screened_moves.generated if screened_moves is not None else 0
    return rows


def _worker(spec,representation_path,budget):
    from joblib.externals import cloudpickle
    from threadpoolctl import threadpool_limits
    global _REP
    threadpool_limits(limits=1)
    if _REP is None:
        with open(representation_path,"rb") as f:_REP=cloudpickle.load(f)
    packet,q,seed,variant,sample,draw,project,heldout,endpoint_types,prior_weight,critic_path,critic_weight,screen_factor=spec
    condition=ArtificialCondition.from_vector(q)
    critic=None
    if critic_path:
        if critic_path=="known_checker":
            # Explicit, non-learned upper-bound score. Never part of the
            # primary latent-generation arms or the learned critic benchmark.
            class KnownChecker:
                def __init__(self,c):self.check=ArtificialGrammar(c)
                def predict_graphs(self,graphs,q):
                    return np.asarray([np.log1p(self.check.error(g).total) for g in graphs])
            critic=KnownChecker(condition)
        else:
            if critic_path not in _CRITICS:
                from scripts.artificial_joint_critic import load_critic
                _CRITICS[critic_path]=load_critic(critic_path)
            critic=_CRITICS[critic_path]
    rows=evaluate_packet(packet,condition,budget,seed,lambda gs:encode_from_representation(_REP,gs),
                         method_prefix=variant+("_count_prior" if project else "")+("_edge_convention" if endpoint_types else "")+(f"_learned_prior{prior_weight:g}" if prior_weight else "")+((f"_known_checker{critic_weight:g}" if critic_path=="known_checker" else f"_critic{critic_weight:g}") if critic else "")+(f"_screen{screen_factor}" if screen_factor else ""),project_counts=project,endpoint_types=endpoint_types,prior_weight=prior_weight,critic=critic,critic_weight=critic_weight,screen_factor=screen_factor)
    for r in rows:r.update(sample=sample,draw=draw,heldout=heldout,seed=seed,study="joint_set")
    return rows

_REP=None
_CRITICS={}


def encode_from_representation(rep,graphs):
    """Feature agent's fixed training-only encoder, with flexible saved schema."""
    if hasattr(rep,"encode"):
        return rep.encode(graphs)
    if isinstance(rep,dict):
        kernel=rep.get("kernel",rep.get("node_kernel"));svd=rep.get("svd",rep.get("node_svd"));scaler=rep.get("scaler",rep.get("node_scaler"))
    else:kernel,svd,scaler=rep
    from scipy.sparse import vstack
    rows=kernel.transform(graphs)
    return scaler.transform(svd.transform(vstack(rows))).astype(np.float32).reshape(len(graphs),len(graphs[0]),-1)


def run(data,model_dir,output,variants,budget,draws,workers,project=False,split='heldout',endpoint_types=False,priors=(),head_variant='generic_head',critic_path=None,critic_weights=(),combined=False,screen_factor=0):
    import pandas as pd
    from joblib import Parallel,delayed,parallel_config
    from scripts.artificial_joint_set_generator import load_models,predict_conditions
    data=Path(data);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    groups=[]
    for name in ("heldout","seen") if split=="both" else (split,):
        d=np.load(data/f"{name}.npz");groups.extend((v,name=="heldout") for v in np.unique(d["q"],axis=0))
    q=np.stack([v for v,_ in groups]);heldout=[h for _,h in groups]
    tasks=[]
    for variant in variants:
        net,head=load_models(model_dir,variant=variant,device="cpu",head_variant=head_variant)
        prefix=variant+("_adapted_head" if head_variant!="generic_head" else "")
        for draw in range(draws):
            packets=predict_conditions(net,head,q,device="cpu",draw_seed=914+draw)
            assert len(packets)==len(q)
            for i,(p,t) in enumerate(zip(packets,q)):
                tasks.append((p,t,914+i*draws+draw,prefix,i*draws+draw,draw,False,heldout[i],False,0.,None,0.,0))
                if project:tasks.append((p,t,914+i*draws+draw,prefix,i*draws+draw,draw,True,heldout[i],False,0.,None,0.,0))
                if endpoint_types:tasks.append((p,t,914+i*draws+draw,prefix,i*draws+draw,draw,False,heldout[i],True,0.,None,0.,0))
                for weight in priors:tasks.append((p,t,914+i*draws+draw,prefix,i*draws+draw,draw,False,heldout[i],False,weight,None,0.,0))
                for weight in critic_weights:
                    tasks.append((p,t,914+i*draws+draw,prefix,i*draws+draw,draw,False,heldout[i],False,0.,str(critic_path),weight,0))
                    if screen_factor:tasks.append((p,t,914+i*draws+draw,prefix,i*draws+draw,draw,False,heldout[i],False,0.,str(critic_path),weight,screen_factor))
                    if combined:
                        for prior in priors:
                            tasks.append((p,t,914+i*draws+draw,prefix,i*draws+draw,draw,False,heldout[i],False,prior,str(critic_path),weight,0))
                            if screen_factor:tasks.append((p,t,914+i*draws+draw,prefix,i*draws+draw,draw,False,heldout[i],False,prior,str(critic_path),weight,screen_factor))
    start=time.perf_counter();rows=[]
    with (output/"partial.jsonl").open("w") as f,parallel_config(backend="loky",inner_max_num_threads=1):
        stream=Parallel(n_jobs=workers,batch_size=1,return_as="generator_unordered")(
            delayed(_worker)(s,str(data/"representation.pkl"),budget) for s in tasks)
        for k,res in enumerate(stream,1):
            for r in res:f.write(json.dumps(r,allow_nan=False)+"\n")
            f.flush();rows.extend(res)
            if k%8==0 or k==len(tasks):print(f"Artificial reconstruction {k}/{len(tasks)} {time.perf_counter()-start:.1f}s",flush=True)
    meta=dict(seed=914,protocol="wide",classes=q.tolist(),draws=draws,budget=budget,methods=sorted(set(r["method"] for r in rows)),
              variants=variants,head_variant=head_variant,critic_path=str(critic_path) if critic_path else None,critic_weights=list(critic_weights),heldout_only=split=='heldout',learned_objective="generic typed probability, soft degree, exact N/E then node reembedding; optional explicitly known condition checker upper bound" if str(critic_path)=="known_checker" else "generic typed probability, soft degree, exact N/E then node reembedding; no grammar checker in search")
    (output/"generation.json").write_text(json.dumps(dict(metadata=meta,rows=rows),allow_nan=False))
    frame=pd.DataFrame(rows);frame["node_mse"]=pd.to_numeric(frame["node_mse"],errors="coerce")
    summary=frame.groupby(["heldout","method"]).agg(draws=("sample","size"),valid=("valid_graph","mean"),exact_class=("exact_class","mean"),
        mean_error=("error","mean"),mean_node_mse=("node_mse","mean"),seconds=("seconds","median")).reset_index()
    summary.to_csv(output/"summary.csv",index=False)
    measured=[]
    for r in rows:
        for name,target in zip(PARAMETERS,r["condition"]):
            value=r["realized"][name]
            lengths=r["realized"]["arm_lengths"] if name=="ray_length" else None
            measured.append(dict(method=r["method"],sample=r["sample"],heldout=r["heldout"],parameter=name,requested=target,realized=value,
                measurable=value is not None,exact=bool(value is not None and (all(x==target for x in lengths) if lengths is not None else value==target)),
                absolute_error=(float(np.mean([abs(x-target) for x in lengths])) if lengths else abs(value-target)) if value is not None else None))
    m=pd.DataFrame(measured);m.to_csv(output/"parameter_measurements.csv",index=False)
    stats=[]
    for (split_held,method,param),g in m.groupby(["heldout","method","parameter"]):
        v=g[g.measurable]
        stats.append(dict(method=method,parameter=param,heldout=split_held,requests=len(g),coverage=g.measurable.mean(),exact_rate=g.exact.mean(),
            mae=v.absolute_error.mean(),pearson=v.requested.corr(v.realized) if len(v)>1 else None,
            spearman=v.requested.corr(v.realized,method="spearman") if len(v)>1 else None))
    pd.DataFrame(stats).to_csv(output/"parameter_summary.csv",index=False)
    render(rows,output)
    print(summary.to_string(index=False),flush=True)


def render(rows,out):
    import matplotlib.pyplot as plt
    from conditional_node_field_graph_generator.extensions.demo.artificial_grammar_plots import graph_from_row
    methods=sorted(set(r["method"] for r in rows if r["method"].endswith("node_search"))) or sorted(set(r["method"] for r in rows))
    samples=sorted(set(r["sample"] for r in rows))[::max(1,len(set(r["sample"] for r in rows))//8)][:8]
    fig,ax=plt.subplots(len(methods),len(samples),figsize=(2.7*len(samples),2.7*len(methods)),squeeze=False)
    index={(r["method"],r["sample"]):r for r in rows}
    for i,method in enumerate(methods):
        for j,sample in enumerate(samples):
            r=index.get((method,sample));a=ax[i,j];a.axis("off")
            if r is None:continue
            g=graph_from_row(r);pos=nx.spring_layout(g,seed=914)
            cols=["#d95b59","#397bb9","#389a72"]
            nx.draw_networkx(g,pos,node_color=[cols[d["label"]//3] for _,d in g.nodes(data=True)],with_labels=False,
                            node_size=55,width=.8,ax=a)
            a.set_title(f"{tuple(r['condition'][:4])}\nerror {r['error']:.2f}"+(" ✓" if r["exact_class"] else ""),fontsize=9)
            if j==0:a.text(-.04,.5,method,rotation=90,transform=a.transAxes,va="center",fontsize=8)
    fig.tight_layout();fig.savefig(out/"generated_gallery.png",dpi=145);plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path(".artifacts/artificial_joint_set/wide"))
    p.add_argument("--models",type=Path,default=Path(".artifacts/artificial_joint_set/wide/models"))
    p.add_argument("--output",type=Path,default=Path(".artifacts/artificial_joint_set/wide/reconstruction"))
    p.add_argument("--variants",nargs="+",default=["joint_matched","joint_realizable"])
    p.add_argument("--budget",type=int,default=96);p.add_argument("--draws",type=int,default=2)
    p.add_argument("--workers",type=int,default=4);p.add_argument("--project-counts",action="store_true");p.add_argument("--split",choices=("heldout","seen","both"),default="heldout");p.add_argument("--endpoint-types",action="store_true");p.add_argument("--learned-priors",type=float,nargs="*",default=[]);p.add_argument("--head-variant",default="generic_head");p.add_argument("--critic-path",type=Path);p.add_argument("--critic-weights",type=float,nargs="*",default=[]);p.add_argument("--combined",action="store_true");p.add_argument("--screen-factor",type=int,default=0)
    a=p.parse_args();run(a.data,a.models,a.output,a.variants,a.budget,a.draws,a.workers,a.project_counts,a.split,a.endpoint_types,a.learned_priors,a.head_variant,a.critic_path,a.critic_weights,a.combined,a.screen_factor)
