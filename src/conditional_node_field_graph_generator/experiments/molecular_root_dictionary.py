"""Select a coherent multiset of rooted NSPPK contributions from training data.

Rather than independently sampling plausible nodes, choose them with the
exact additive global condition as an objective. A coordinate-exchange
algorithm minimizes the raw NSPPK residual subject to the inferred atom
inventory. Each selected root is an actual observed training-node vector.
The resulting node set is passed to a learned typed graph decoder; only
actual re-embedding of the decoded graph can certify graph-level fidelity.
"""
from __future__ import annotations
import argparse,os,time
from pathlib import Path
import numpy as np
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from scipy.sparse import vstack,csr_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesClassifier
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import (parse_case,read_json_gz,write_json_gz,scaffold_group,executor_map,
    pair_features,solve_typed_graph,VectorOnlyGenerator,score_candidate)
from conditional_node_field_graph_generator.domains.molecular_features import ELEMENTS,typed_graph
from conditional_node_field_graph_generator.domains.molecular_additive_nsppk import AdditiveRawFeatures,exact_graph_counts
from conditional_node_field_graph_generator.experiments.molecular_absolute_count_curve import CountHead,project_integer_counts
from conditional_node_field_graph_generator.experiments.molecular_inventory_prediction import inventory
from conditional_node_field_graph_generator.experiments.molecular_cycle_rank import cycle_rank
from conditional_node_field_graph_generator.experiments.molecular_nsppk_raw_condition import RawAugmentedGenerator
from conditional_node_field_graph_generator.experiments.molecular_nsppk_worker import initialize_model

def select_degree_profile(labels,bank,bank_labels,desired_degree_sum,rng):
    degrees=np.rint(bank[:,1].toarray().ravel()).astype(int)
    # DP over exact degree sum: learned local empirical degree frequencies
    # per atom type. No topology or true node degrees enter the selection.
    costs=np.full((len(labels)+1,desired_degree_sum+1),np.inf);costs[0,0]=0
    prev=np.full(costs.shape,-1,int)
    for i,t in enumerate(labels,1):
        options,counts=np.unique(degrees[bank_labels==t],return_counts=True)
        for d,c in zip(options,counts):
            if d<1 or d>desired_degree_sum:continue
            penalty=-np.log(c/counts.sum())+float(rng.uniform(0,.05))
            val=costs[i-1,:desired_degree_sum+1-d]+penalty
            better=val<costs[i,d:]
            costs[i,d:][better]=val[better];prev[i,d:][better]=d
    if not np.isfinite(costs[-1,desired_degree_sum]):return None
    out=[];s=desired_degree_sum
    for i in range(len(labels),0,-1):
        d=prev[i,s];out.append(d);s-=d
    return np.asarray(out[::-1],int)

def node_neighbor_inventory(case):
    a=case.adjacency;labels=case.atoms
    result=np.zeros((len(labels),len(ELEMENTS),3),np.int16)
    i,j=np.where(a>0)
    np.add.at(result,(i,labels[j],a[i,j]-1),1)
    return result

def root_handshake_metadata(cases):
    neighbors=np.concatenate([node_neighbor_inventory(c) for c in cases])
    labels=np.concatenate([c.atoms for c in cases]);A=len(ELEMENTS)
    pairs={(a,b):i for i,(a,b) in enumerate((a,b) for a in range(A) for b in range(a+1,A))}
    balance=np.zeros((len(labels),len(pairs)*3),np.int16)
    same=np.zeros((len(labels),A*3),np.int16)
    for label in range(A):
        rows=np.flatnonzero(labels==label)
        same[rows,3*label:3*label+3]=neighbors[rows,label]
        for other in range(A):
            if other==label:continue
            j=pairs[tuple(sorted((label,other)))]
            balance[rows,3*j:3*j+3]=neighbors[rows,other]*(1 if label<other else -1)
    return neighbors,balance,same,neighbors.sum(1)

def handshake_violation(balance,same,bond_stubs,bond_prior):
    return (balance.astype(float)**2).sum(-1)+(same%2).sum(-1)+.25*((bond_stubs-2*np.asarray(bond_prior))**2).sum(-1)

def match_root_sum(q,bank,bank_labels,atom_counts,seed,*,passes=12,exact_degree_sum=None,start=None,
                   bank_embeddings=None,prior_embeddings=None,prior_weight=0.,compatibility=None,bond_prior=None,compat_weight=.3):
    """Optimize the actual raw root sum by bounded coordinate exchanges."""
    q=np.asarray(q,float).ravel();bank=csr_matrix(bank,dtype=np.float64)
    labels=np.repeat(np.arange(len(atom_counts)),np.asarray(atom_counts,int))
    rng=np.random.default_rng(seed)
    degrees=np.rint(bank[:,1].toarray().ravel()).astype(int)
    profile=select_degree_profile(labels,bank,bank_labels,exact_degree_sum,rng) if exact_degree_sum is not None else None
    choices=[]
    for i,t in enumerate(labels):
        ix=np.flatnonzero((bank_labels==t)&(degrees==profile[i])) if profile is not None else np.flatnonzero(bank_labels==t)
        if not len(ix):raise ValueError(f"Root dictionary lacks required atom type {t}")
        choices.append(ix)
    norms=np.asarray(bank.multiply(bank).sum(1)).ravel()
    if prior_weight:
        if bank_embeddings is None or prior_embeddings is None or len(prior_embeddings)!=len(labels):
            raise ValueError("A root proposal prior must align with bank and requested slots.")
        prior_scale=float(prior_weight)*float(q@q)/len(labels)
        prior_cost=np.stack([prior_scale*((bank_embeddings-z)**2).mean(-1) for z in prior_embeddings])
    else:prior_cost=None
    selected=np.array([rng.choice(ix) for ix in choices],int)
    if start is not None:
        # Match a coherent seed's atoms to requested slots whenever possible.
        for i,ix in enumerate(choices):
            accepted=np.intersect1d(ix,start)
            if len(accepted):selected[i]=rng.choice(accepted)
    if compatibility is not None:
        balances,selfs,stubs=compatibility
        if bond_prior is None:raise ValueError("Handshake compatibility requires inferred bond inventory.")
        factor=float(compat_weight)*float(q@q)/max(1.,2*sum(bond_prior))
        btotal=balances[selected].sum(0);stotal=selfs[selected].sum(0);dtotal=stubs[selected].sum(0)
        handshake_cost=lambda b,s,d:factor*handshake_violation(b,s,d,bond_prior)
    total=np.asarray(bank[selected].sum(0)).ravel()
    initial=float(np.linalg.norm(total-q)/np.linalg.norm(q))
    init_obj=float(np.sum((total-q)**2))+(float(prior_cost[np.arange(len(labels)),selected].sum()) if prior_cost is not None else 0.)
    if compatibility is not None:init_obj+=float(handshake_cost(btotal,stotal,dtotal))
    for _ in range(passes):
        changed=False
        for i in rng.permutation(len(labels)):
            old=selected[i];residual=q-total+bank[old].toarray().ravel();ix=choices[i]
            costs=norms[ix]-2*np.asarray(bank[ix]@residual).ravel()
            j=int(ix[np.argmin(costs)])
            if prior_cost is not None:costs=costs+prior_cost[i,ix]
            if compatibility is not None:
                costs=costs+handshake_cost(btotal-balances[old]+balances[ix],stotal-selfs[old]+selfs[ix],dtotal-stubs[old]+stubs[ix])
            j=int(ix[np.argmin(costs)])
            oldcost=norms[old]-2*float(np.asarray(bank[old]@residual).item())
            if prior_cost is not None:oldcost+=prior_cost[i,old]
            if compatibility is not None:oldcost+=float(handshake_cost(btotal,stotal,dtotal))
            if costs.min()<oldcost-1e-8:
                total += (bank[j]-bank[old]).toarray().ravel()
                if compatibility is not None:
                    btotal+=balances[j]-balances[old];stotal+=selfs[j]-selfs[old];dtotal+=stubs[j]-stubs[old]
                selected[i]=j;changed=True
        if not changed:break
    final=float(np.linalg.norm(total-q)/np.linalg.norm(q))
    end_obj=float(np.sum((total-q)**2))+(float(prior_cost[np.arange(len(labels)),selected].sum()) if prior_cost is not None else 0.)
    if compatibility is not None:end_obj+=float(handshake_cost(btotal,stotal,dtotal))
    assert end_obj<=init_obj+1e-6*max(1.,init_obj)
    return selected,labels,initial,final,profile is not None

class RootDictionaryDecoder:
    """Learn a typed pair decoder on the same observed local/root representation."""
    def __init__(self,raw,train,seed,workers):
        self.raw=raw;self.train=train;self.workers=workers;self.seed=seed
        self.root_svd=raw.node_kernel.root_svd
        q=raw.graph_rows(train)
        self.q_scale=StandardScaler().fit(self.root_svd.transform(q))
        self.node_scale=StandardScaler().fit(vstack(raw.node_rows(train)).toarray())
        self.node_scale.scale_=np.maximum(self.node_scale.scale_,.05)
        self.train_embeddings=[self.node_scale.transform(z.toarray()).astype(np.float32) for z in raw.node_rows(train)]
        self.train_smiles={c.smiles for c in train};self.feasibility=None;self.r=self
        self.q_train=self.q_scale.transform(self.root_svd.transform(q)).astype(np.float32)
        rng=np.random.default_rng(seed);feats=[];labels=[]
        max_pairs=max(12,min(64,240000//len(train)))
        for c,z,qz in zip(train,self.train_embeddings,self.q_train):
            u,v=np.triu_indices(len(z),1);idx=rng.choice(len(u),min(len(u),max_pairs),replace=False)
            u,v=u[idx],v[idx];feats.append(pair_features(z,u,v,qz));labels.append(c.adjacency[u,v])
        self.pair=ExtraTreesClassifier(n_estimators=48,min_samples_leaf=4,max_depth=20,max_features=.7,n_jobs=workers,random_state=seed).fit(np.concatenate(feats),np.concatenate(labels))
    fit_feasibility=VectorOnlyGenerator.fit_feasibility
    violations=VectorOnlyGenerator.violations
    score=RawAugmentedGenerator.score
    refine=RawAugmentedGenerator.refine
    def encode_batch(self,atoms,batch,*,graph=True):
        gs=[typed_graph(atoms,a) for a in batch]
        rows=self.raw.node_kernel.transform(gs)
        z=self.node_scale.transform(vstack(rows).toarray()).astype(np.float32).reshape(len(batch),len(atoms),-1)
        if graph:
            q=self.raw.graph_kernel.transform(gs).toarray();q=q/np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-12)
        else:q=None
        return z,q
    def decode(self,atoms,z,q,degree,bond_prior,edges,neighbors=None,hard_degree=False):
        cond=self.q_scale.transform(self.root_svd.transform(q[None]))[0].astype(np.float32)
        i,j=np.triu_indices(len(atoms),1)
        pred=self.pair.predict_proba(pair_features(z,i,j,cond))
        p=np.full((len(i),4),1e-6);p[:,self.pair.classes_.astype(int)]=pred
        return solve_typed_graph(atoms,p,degree,edges,bond_count_prior=bond_prior,required_edge_count=edges,
                                 required_degrees=degree if hard_degree else None,
                                 neighbor_inventory=neighbors,neighbor_inventory_weight=.8,time_limit=6.)

def eval_root_dictionary(gen,proposal,target,req,budget,seed):
    q,atoms,z,deg,bonds,edges,a0,*extras=proposal
    neighbors,hard_degree=extras if extras else (None,False)
    t=time.perf_counter()
    if a0 is None:atoms,a=gen.decode(atoms,z,q,deg,bonds,edges,neighbors,hard_degree)
    else:a=a0
    result=[gen.score(atoms,a,z,q,target,"initial",time.perf_counter()-t,0,req)]
    for method in ("graph_raw_plus_feasibility","graph_raw_only_feasibility"):
        t=time.perf_counter()
        b,e=(None,0) if a is None else gen.refine(atoms,a,z,q,method,budget,seed)
        result.append(gen.score(atoms,b,z,q,target,method,time.perf_counter()-t,e,req))
    if neighbors is not None:
        from types import SimpleNamespace
        for row in result:
            if row["valid"]:
                c=SimpleNamespace(atoms=np.asarray(row["atoms"]),adjacency=np.asarray(row["adjacency"]))
                row["neighbor_inventory_l1"]=float(np.abs(node_neighbor_inventory(c)-neighbors).sum()/len(atoms))
            else:row["neighbor_inventory_l1"]=None
    return result

def run(cohort,out,size,workers,targets,draws,budget,seed,challenge,compatibility=False,variant_filter=None,save_banks=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);m=read_json_gz(cohort)
    train=executor_map(parse_case,m["train"][:size],workers)
    query=executor_map(parse_case,m["targets"][:targets] if challenge is None else read_json_gz(challenge)["metadata"]["targets"][:targets],workers)
    assert not set(executor_map(scaffold_group,train,workers))&set(executor_map(scaffold_group,query,workers))
    raw=AdditiveRawFeatures(train,workers,keep_roots=True,root_dim=64,seed=seed);raw.condition_only(query)
    qtrain=raw.graph_rows(train);qtest=raw.graph_rows(query).toarray()
    n,e,rank=exact_graph_counts(qtest)
    count_head=CountHead(.01 if size<=4000 else 1.).fit(qtrain,np.stack([np.r_[inventory(c),cycle_rank(c)] for c in train]))
    inv=count_head.predict(qtest)
    decoder=RootDictionaryDecoder(raw,train,seed,workers);decoder.fit_feasibility()
    print("Root dictionary pair decoder and feasibility fitted",flush=True)
    labels=np.concatenate([c.atoms for c in train]);emb=np.concatenate(decoder.train_embeddings)
    offsets=np.r_[0,np.cumsum([len(c.atoms) for c in train])]
    norms=np.asarray(qtrain.multiply(qtrain).sum(1)).ravel()
    train_n=np.array([len(c.atoms) for c in train]);train_rank=np.array([cycle_rank(c) for c in train])
    tasks=[];query_banks={}
    variants=("retrieval_seed","retrieval_count_seed","retrieval_inventory_seed","root_sum","root_sum_degree")
    train_inv=np.stack([inventory(c) for c in train])
    meta_neighbors,meta_balance,meta_same,meta_stubs=root_handshake_metadata(train) if compatibility else (None,None,None,None)
    if compatibility:variants=variants+("root_sum_degree_neighbor","root_sum_compat","root_sum_compat_hard_degree")
    for i,q in enumerate(qtest):
        a_counts=project_integer_counts(inv[i,1:1+len(ELEMENTS)],n[i]);b_counts=project_integer_counts(inv[i,1+len(ELEMENTS):-1],e[i])
        dist=norms+q@q-2*np.asarray(qtrain@q).ravel()
        nearest=np.argsort(dist)
        same=nearest[(train_n[nearest]==n[i])&(train_rank[nearest]==rank[i])]
        ids=np.unique(np.r_[nearest[:128],same[:64]])
        global_idx=np.concatenate([np.arange(offsets[j],offsets[j+1]) for j in ids])
        # Rare atom classes may be absent from a small neighborhood. Include
        # their closest available training graphs, still train-only.
        for atom_type in np.flatnonzero(a_counts):
            if not (labels[global_idx]==atom_type).any():
                for j in nearest:
                    if (train[j].atoms==atom_type).any():
                        global_idx=np.unique(np.r_[global_idx,np.arange(offsets[j],offsets[j+1])]);break
        bank=raw.root_bank[global_idx];bank_labels=labels[global_idx]
        if save_banks:
            query_banks[i]=dict(bank=bank,labels=bank_labels,embeddings=emb[global_idx],
                atom_counts=a_counts,bond_counts=b_counts,n=int(n[i]),edges=int(e[i]),q=q,
                neighbors=meta_neighbors[global_idx] if compatibility else None,
                balance=meta_balance[global_idx] if compatibility else None,
                same=meta_same[global_idx] if compatibility else None,
                stubs=meta_stubs[global_idx] if compatibility else None)
        if not set(np.flatnonzero(a_counts))<=set(bank_labels):raise ValueError("Predicted atom type absent from training set.")
        for draw in range(draws):
            near=int(nearest[draw]);c=train[near];zz=decoder.train_embeddings[near]
            req=dict(train_size=size,target_id=i,draw=draw,variant="retrieval_seed",task="root_dictionary",
                 target_smiles=query[i].smiles,target_n=len(query[i].atoms),predicted_n=len(c.atoms),
                 predicted_cycle_rank=int(rank[i]),root_initial_l2=float(np.sqrt(max(0,dist[near]))/np.linalg.norm(q)),
                 root_sum_l2=float(np.sqrt(max(0,dist[near]))/np.linalg.norm(q)))
            tasks.append(((q,c.atoms,zz,(c.adjacency>0).sum(1),None,None,c.adjacency),query[i],req))
            same_inv=same[np.all(train_inv[same,1:1+len(ELEMENTS)]==a_counts,axis=1)&
                          np.all(train_inv[same,1+len(ELEMENTS):]==b_counts,axis=1)]
            for vname,pool in (("retrieval_count_seed",same),("retrieval_inventory_seed",same_inv)):
                exact_inventory=vname=="retrieval_inventory_seed" and len(pool)>0
                selected_pool=pool if len(pool) else same if len(same) else nearest
                j=int(selected_pool[draw%len(selected_pool)]);sc=train[j];sz=decoder.train_embeddings[j]
                distance=float(np.sqrt(max(0,dist[j]))/np.linalg.norm(q))
                record=dict(req,variant=vname,predicted_n=len(sc.atoms),root_initial_l2=distance,root_sum_l2=distance,
                            count_match=bool(train_n[j]==n[i] and train_rank[j]==rank[i]),inventory_match=bool(exact_inventory))
                tasks.append(((q,sc.atoms,sz,(sc.adjacency>0).sum(1),None,None,sc.adjacency),query[i],record))
            start=global_idx.searchsorted(np.arange(offsets[near],offsets[near+1]))
            start=start[start<len(global_idx)]
            for variant,degree_sum in (("root_sum",None),("root_sum_degree",2*int(e[i]))):
                select,atoms,initial,final,degree_exact=match_root_sum(q,bank,bank_labels,a_counts,seed+i*100+draw,
                    exact_degree_sum=degree_sum,start=start)
                gi=global_idx[select];zz=emb[gi]
                degree=np.asarray(raw.root_bank[gi,1].toarray()).ravel()
                req=dict(train_size=size,target_id=i,draw=draw,variant=variant,task="root_dictionary",
                    target_smiles=query[i].smiles,target_n=len(query[i].atoms),predicted_n=int(n[i]),
                    predicted_cycle_rank=int(rank[i]),root_initial_l2=initial,root_sum_l2=final,
                    degree_profile_exact=degree_exact,predicted_atom_inventory=a_counts.tolist())
                tasks.append(((q,atoms,zz,degree,b_counts,int(e[i]),None),query[i],req))
                if compatibility and variant=="root_sum_degree":
                    neigh=meta_neighbors[gi]
                    bal=meta_balance[gi].sum(0);ss=meta_same[gi].sum(0);bs=meta_stubs[gi].sum(0)
                    violation=float(handshake_violation(bal,ss,bs,b_counts))
                    extra=dict(req,variant="root_sum_degree_neighbor",handshake_violation=violation)
                    tasks.append(((q,atoms,zz,degree,b_counts,int(e[i]),None,neigh,False),query[i],extra))
            if compatibility:
                comp=(meta_balance[global_idx],meta_same[global_idx],meta_stubs[global_idx])
                select,atoms,initial,final,degree_exact=match_root_sum(q,bank,bank_labels,a_counts,seed+i*100+draw,
                    exact_degree_sum=2*int(e[i]),start=start,compatibility=comp,bond_prior=b_counts,compat_weight=.3)
                gi=global_idx[select];zz=emb[gi];degree=np.asarray(raw.root_bank[gi,1].toarray()).ravel()
                neigh=meta_neighbors[gi]
                violation=float(handshake_violation(meta_balance[gi].sum(0),meta_same[gi].sum(0),meta_stubs[gi].sum(0),b_counts))
                for name,hard in (("root_sum_compat",False),("root_sum_compat_hard_degree",bool(degree_exact))):
                    req=dict(train_size=size,target_id=i,draw=draw,variant=name,task="root_dictionary",
                        target_smiles=query[i].smiles,target_n=len(query[i].atoms),predicted_n=int(n[i]),
                        predicted_cycle_rank=int(rank[i]),root_initial_l2=initial,root_sum_l2=final,
                        degree_profile_exact=degree_exact,predicted_atom_inventory=a_counts.tolist(),
                        handshake_violation=violation)
                    tasks.append(((q,atoms,zz,degree,b_counts,int(e[i]),None,neigh,hard),query[i],req))
        print(f"Root set matching query {i+1}/{len(query)}",flush=True)
    if variant_filter is not None:
        if not set(variant_filter)<=set(variants):raise ValueError("Unknown root dictionary variants.")
        variants=tuple(variant_filter);tasks=[x for x in tasks if x[2]["variant"] in variants]
    # Workers need only fitted node/graph encoders, not the root dictionary.
    from types import SimpleNamespace
    decoder.raw=SimpleNamespace(graph_kernel=raw.graph_kernel,node_kernel=raw.node_kernel)
    decoder.train=None;decoder.train_embeddings=None;decoder.q_train=None;decoder.pair.n_jobs=1
    path=out/".root_eval.pkl"
    with path.open("wb") as f:cloudpickle.dump(decoder,f)
    if save_banks:
        with (out/"root-banks.pkl").open("wb") as f:
            cloudpickle.dump(dict(banks=query_banks,tasks=tasks,size=size,targets=[c.smiles for c in query],
                draws=draws,seed=seed,variants=variants,budget=budget),f)
    del query_banks,raw,train,emb,labels,qtrain
    import gc,psutil;gc.collect()
    w=max(1,min(workers,len(tasks),int(max(1,psutil.virtual_memory().available-2*1024**3)//(450*1024**2+2*path.stat().st_size))))
    from conditional_node_field_graph_generator.experiments.molecular_nsppk_worker import evaluate_root_dictionary
    print(f"Root dictionary decoding {len(tasks)} requests / {w} processes",flush=True)
    rows=[];now=time.perf_counter()
    try:
        with parallel_config(backend="loky",inner_max_num_threads=1):
            if w==1:stream=(eval_root_dictionary(decoder,p,t,r,budget,seed+r["target_id"]*draws+r["draw"]) for p,t,r in tasks)
            else:stream=Parallel(n_jobs=w,initializer=initialize_model,initargs=(str(path.resolve()),),
                batch_size=1,return_as="generator_unordered")(delayed(evaluate_root_dictionary)(p,t,r,budget,seed+r["target_id"]*draws+r["draw"]) for p,t,r in tasks)
            for i,x in enumerate(stream,1):
                rows.extend(x)
                if i%8==0 or i==len(tasks):print(f"Root decode {i}/{len(tasks)} in {time.perf_counter()-now:.1f}s",flush=True)
    finally:
        if save_banks:path.replace(out/"evaluation-model.pkl")
        else:path.unlink(missing_ok=True)
    rows.sort(key=lambda r:(r["variant"],r["target_id"],r["draw"],r["method"]))
    metadata=dict(train_size=size,targets=[c.smiles for c in query],draws=draws,
        variants=variants,methods=("initial","graph_raw_plus_feasibility","graph_raw_only_feasibility"),budget=budget,seed=seed)
    if "exclusion_targets" in m:metadata["exclusion_targets"]=m["exclusion_targets"]
    write_json_gz(out/"challenge.json.gz",dict(metadata=metadata,rows=rows))
    print(f"COMPLETE root dictionary: {len(rows)} outcomes",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort",type=Path,default=Path(".artifacts/molecular_nsppk_conditioning/cohort.json.gz"))
    p.add_argument("--output",type=Path,default=Path(".artifacts/molecular_root_dictionary"))
    p.add_argument("--size",type=int,default=4000);p.add_argument("--targets",type=int,default=16)
    p.add_argument("--draws",type=int,default=2);p.add_argument("--budget",type=int,default=64)
    p.add_argument("--workers",type=int,default=8);p.add_argument("--seed",type=int,default=914)
    p.add_argument("--challenge",type=Path,default=None)
    p.add_argument("--compatibility",action="store_true")
    p.add_argument("--variants",nargs="+",default=None)
    p.add_argument("--save-banks",action="store_true")
    a=p.parse_args();run(a.cohort,a.output,a.size,a.workers,a.targets,a.draws,a.budget,a.seed,a.challenge,a.compatibility,a.variants,a.save_banks)


def field_root_proposal(raw,train,field,conditioning,query_raw,predicted_counts,draws,seed,
                        *,initial_batch=None,prior_weight=0.,exact_degrees=False):
    """Build an exchangeable root-selected proposal compatible with the fitted field.

    Search only actual training-node roots. Optionally regularize selected
    vectors towards the sequential transformer's output, while jointly
    optimizing the raw NSPPK sum and respecting predicted atom quotas.
    """
    import torch
    from torch import nn
    from scipy.optimize import linear_sum_assignment
    from conditional_node_field_graph_generator.conditional_mixture_proposal import NodeMixtureProposal
    if raw.root_bank is None:raise ValueError("Root bank must have been retained.")
    qtrain=raw.graph_rows(train);norms=np.asarray(qtrain.multiply(qtrain).sum(1)).ravel()
    root_labels=np.concatenate([c.atoms for c in train])
    offsets=np.r_[0,np.cumsum([len(c.atoms) for c in train])]
    embeds=np.concatenate([field.x_scaler.transform(z.toarray()).astype(np.float32) for z in raw.node_rows(train)])
    ntrain=np.array([len(c.atoms) for c in train]);rtrain=np.array([cycle_rank(c) for c in train])
    cap=field.model.number_of_rows_per_example
    arrays=np.zeros((len(query_raw)*draws,cap,embeds.shape[1]),np.float32)
    masks=np.zeros(arrays.shape[:2],bool);diagnostics=[]
    for i,q in enumerate(query_raw):
        n,a_counts,b_counts=predicted_counts[i]
        E=int(b_counts.sum());rank=E-n+1
        dist=norms+q@q-2*np.asarray(qtrain@q).ravel()
        nearest=np.argsort(dist);same=nearest[(ntrain[nearest]==n)&(rtrain[nearest]==rank)]
        ids=np.unique(np.r_[nearest[:128],same[:64]])
        gi=np.concatenate([np.arange(offsets[j],offsets[j+1]) for j in ids])
        for atom_type in np.flatnonzero(a_counts):
            if not (root_labels[gi]==atom_type).any():
                for j in nearest:
                    if (train[j].atoms==atom_type).any():
                        gi=np.unique(np.r_[gi,np.arange(offsets[j],offsets[j+1])]);break
        bank=raw.root_bank[gi];labels=root_labels[gi]
        for draw in range(draws):
            k=i*draws+draw;prior=None
            if initial_batch is not None:
                active=np.flatnonzero(initial_batch.node_presence_mask[k])
                z=field.x_scaler.transform(np.asarray(initial_batch.node_embeddings_list[k]))
                label_p=np.full((n,len(ELEMENTS)),1e-8)
                for j,label in enumerate(field.node_label_classes_):
                    if str(label) in ELEMENTS:label_p[:,ELEMENTS.index(str(label))]=initial_batch.node_label_probabilities[k][active,j]
                slots=np.repeat(np.arange(len(ELEMENTS)),a_counts)
                row,col=linear_sum_assignment(-np.log(np.maximum(label_p[:,slots],1e-8)))
                prior=np.empty_like(z);prior[col]=z[row]
            start_idx=int(nearest[draw]);start=gi.searchsorted(np.arange(offsets[start_idx],offsets[start_idx+1]))
            start=start[start<len(gi)]
            sel,_,ini,final,degree_exact=match_root_sum(q,bank,labels,a_counts,seed+i*100+draw,exact_degree_sum=2*E if exact_degrees else None,
                                     start=start,bank_embeddings=embeds[gi] if prior is not None else None,
                                     prior_embeddings=prior,prior_weight=prior_weight)
            arrays[k,:n]=embeds[gi[sel]];masks[k,:n]=True
            diagnostics.append(dict(root_initial_l2=ini,root_sum_l2=final,degree_profile_exact=degree_exact,root_prior_weight=prior_weight))
    # Static *proposed* node vectors are just a local adapter for the same
    # joint field API. The scaler signature prevents mismatched coordinates.
    class StaticRootProposal(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding_dim=arrays.shape[-1]
            self.condition_dim=field._compose_condition_array(conditioning).shape[-1]
            self.register_buffer("values",torch.as_tensor(arrays))
            self.register_buffer("presence",torch.as_tensor(masks))
            self.register_buffer("scaler_signature",field._proposal_scaler_signature())
            self.register_buffer("expected_condition",torch.as_tensor(field._transform_condition_array(field._compose_condition_array(conditioning)),dtype=torch.float32))
        def sample(self,condition,node_counts,*,capacity=None,generator=None):
            if capacity!=self.values.shape[1] or condition.shape!=self.expected_condition.shape or not torch.allclose(condition,self.expected_condition,atol=1e-5,rtol=1e-5):
                raise ValueError("Static root proposals belong to a different query or capacity.")
            if not torch.equal(torch.as_tensor(node_counts,device=condition.device).long(),self.presence.sum(1)):
                raise ValueError("Static root population differs from conditioned counts.")
            return NodeMixtureProposal(self.values.clone(),self.presence.clone())
    return StaticRootProposal(),diagnostics
