"""Maintained NodeField score field versus mixture on molecular vector-only requests.

The actual field receives its normal graph-conditioning batch, but node and
edge counts are predictions from a train-only raw NSPPK inventory head. The
target graph is never supplied. All generators share the same chemistry-
constrained typed initializer and learned feasibility-aware raw-NSPPK search.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
import math
import os
import time
import numpy as np
import torch
from scipy.sparse import vstack
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import StandardScaler
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle

from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import (
    RawFeatures,VectorOnlyGenerator,read_json_gz,write_json_gz,parse_case,scaffold_group,executor_map,
    solve_typed_graph,typed_graph,ELEMENTS,GRAPH_KERNEL,score_candidate,
)
from conditional_node_field_graph_generator.experiments.molecular_inventory_prediction import InventoryHead,inventory,discrete_inventory,round_count_distribution
from conditional_node_field_graph_generator.experiments.molecular_cycle_rank import CycleRankHead,cycle_rank
from conditional_node_field_graph_generator.experiments.molecular_absolute_count_curve import CountHead,project_integer_counts
from conditional_node_field_graph_generator.domains.molecular_additive_nsppk import AdditiveRawFeatures,exact_graph_counts
from conditional_node_field_graph_generator.experiments.molecular_residual_proposal import fit_residual_proposal
from conditional_node_field_graph_generator.experiments.molecular_joint_decoder import solve_joint_typed_graph
from conditional_node_field_graph_generator.experiments.molecular_root_dictionary import field_root_proposal
from conditional_node_field_graph_generator.experiments.molecular_root_surrogate import fit_root_surrogate,RootSumGuidance
from conditional_node_field_graph_generator.experiments.molecular_proposal_refinement import fit_proposal_aware_joint_field
from conditional_node_field_graph_generator.experiments.molecular_typed_graph_head import prepare_training,fit_typed_decoder,predict_typed
from conditional_node_field_graph_generator.experiments.molecular_nsppk_raw_condition import RawAugmentedGenerator
from conditional_node_field_graph_generator.conditional_node_field_generator import (
    ConditionalNodeFieldGenerator,GraphConditioningBatch,
)
from conditional_node_field_graph_generator.conditional_node_field_graph_generator import ConditionalNodeFieldGraphGenerator
from conditional_node_field_graph_generator.conditional_node_field_graph_decoder import ConditionalNodeFieldGraphDecoder
from conditional_node_field_graph_generator.experiments.molecular_nsppk_worker import initialize_model,evaluate_full_field

VARIANTS=("score_field","direct_mixture_head","mixture_warm_start")
METHODS=("initial","graph_raw_plus_feasibility","graph_raw_only_feasibility")
BOND_MAP={"single":1,"double":2,"triple":3}


class CachedKernel:
    """Use the precomputed actual NSPPK rows for training, not as model inputs."""
    def __init__(self,raw,kind):
        self.raw=raw;self.kind=kind
        self.kernel=raw.graph_kernel if kind=="graph" else raw.node_kernel
    def fit(self,graphs,targets=None):return self
    def transform(self,graphs):
        gs=list(graphs)
        rows=[]
        for g in gs:
            key=g.graph.get("nsppk_cache_key")
            if key in self.raw.cache and list(g)==list(range(len(g))):
                rows.append(self.raw.cache[key][0 if self.kind=="graph" else 1])
            else:rows.append(self.kernel.transform([g])[0])
        return vstack(rows) if self.kind=="graph" else rows


class FieldEvaluation:
    """CPU-only fitted encoders and feasibility; no field/target graph state."""
    def __init__(self,raw,node_svd,node_scaler,feasibility,train_smiles):
        self.raw=SimpleNamespace(graph_kernel=raw.graph_kernel,node_kernel=raw.node_kernel)
        self.node_svd=node_svd;self.node_scaler=node_scaler
        self.feasibility=feasibility;self.train_smiles=train_smiles;self.r=self
    def encode_batch(self,atoms,batch,*,graph=True):
        gs=[typed_graph(atoms,a) for a in batch]
        nr=self.raw.node_kernel.transform(gs)
        x=vstack(nr)
        if self.node_svd is not None:x=self.node_svd.transform(x)
        elif hasattr(x,"toarray"):x=x.toarray()
        z=self.node_scaler.transform(x).astype(np.float32).reshape(len(batch),len(atoms),-1)
        if graph:
            q=self.raw.graph_kernel.transform(gs).toarray()
            q=q/np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-12)
        else:q=None
        return z,q
    violations=VectorOnlyGenerator.violations
    score=RawAugmentedGenerator.score
    refine=RawAugmentedGenerator.refine


def package_prediction(batch,field,k,q,prediction,node_standardizer,rank_target=None,typed_override=None):
    """Activate predicted slots and assign *learned* inventory to label scores."""
    mask=np.asarray(batch.node_presence_mask[k],bool);active=np.flatnonzero(mask)
    n=len(active)
    if n<2:
        return dict(atoms=np.array([],int),z=np.zeros((0,32)),q=q,prob=np.zeros((0,4)),
                    degree=np.zeros(0),edge_target=0,bonds=np.zeros(3),active_n=n)
    z=node_standardizer.transform(np.asarray(batch.node_embeddings_list[k])).astype(np.float32)
    if len(z)!=n:raise ValueError("NodeField embedding/mask alignment")
    _,counts,bonds=discrete_inventory(prediction,n)
    if rank_target is not None:
        bonds=round_count_distribution(prediction[1+len(ELEMENTS):],min(n*(n-1)//2,n-1+int(rank_target)))
    if typed_override is not None:
        atom_probs,typed_degrees,typed_probs=typed_override
        p=np.asarray(atom_probs[k])[active]
    else:
        p=np.full((n,len(ELEMENTS)),1e-8)
        classes=list(field.node_label_classes_)
        for i,name in enumerate(classes):
            if str(name) in ELEMENTS:p[:,ELEMENTS.index(str(name))]=np.asarray(batch.node_label_probabilities[k])[active,i]
    desired=np.repeat(np.arange(len(ELEMENTS)),counts)
    ii,jj=linear_sum_assignment(-np.log(np.maximum(p[:,desired],1e-8)))
    atoms=np.empty(n,int);atoms[ii]=desired[jj]
    u,v=np.triu_indices(n,1);su,sv=active[u],active[v]
    if typed_override is not None:
        prob=np.asarray(typed_probs[k])[su,sv]
        degrees=np.asarray(typed_degrees[k])[active]
    else:
        exist=batch.edge_probability_matrices[k] if batch.edge_existence_probabilities is None else batch.edge_existence_probabilities[k]
        exist=np.clip(np.asarray(exist)[su,sv],1e-6,1-1e-6)
        prob=np.full((len(u),4),1e-8);prob[:,0]=1-exist
        edge_prob=np.asarray(batch.edge_label_probabilities[k])
        for i,label in enumerate(field.edge_label_classes_):
            if str(label) in BOND_MAP:prob[:,BOND_MAP[str(label)]]=exist*edge_prob[su,sv,i]
        degrees=np.asarray(batch.node_degree_predictions[k])[active]
    return dict(atoms=atoms,z=z,q=q,prob=prob,degree=degrees,
                edge_target=int(bonds.sum()),bonds=bonds,active_n=n,atom_prob=p,atom_inventory=counts)


def evaluate_field_request(ev,proposal,target,request,budget,seed):
    atoms,z,q=proposal["atoms"],proposal["z"],proposal["q"]
    started=time.perf_counter()
    decode_policy=proposal.get("decode_policy")
    decode_diagnostics=None
    if decode_policy=="adaptive":
        if proposal.get("joint_decode_mode") is not None:
            raise ValueError("Adaptive fixed-inventory decoding is not a joint atom decoder.")
        from conditional_node_field_graph_generator.experiments.molecular_constructive_decoder import solve_adaptive_typed_graph
        decode_diagnostics={}
        atoms,a=solve_adaptive_typed_graph(atoms,proposal["prob"],proposal["degree"],proposal["edge_target"],
            bond_count_prior=proposal["bonds"],required_edge_count=proposal.get("required_edges"),
            time_limit=4.,seed=seed,diagnostics=decode_diagnostics)
    elif decode_policy not in (None,"all_pairs"):
        raise ValueError(f"Unknown decode_policy {decode_policy!r}")
    elif proposal.get("joint_decode_mode") is not None:
        atoms,a=solve_joint_typed_graph(proposal["atom_prob"],proposal["prob"],proposal["degree"],
             proposal["edge_target"],proposal["atom_inventory"],proposal["bonds"],
             hard_atom_inventory=proposal["joint_decode_mode"]=="hard_inventory",time_limit=8.)
    else:
        atoms,a=solve_typed_graph(atoms,proposal["prob"],proposal["degree"],proposal["edge_target"],
                            bond_count_prior=proposal["bonds"],required_edge_count=proposal.get("required_edges"),time_limit=4.)
    records=[ev.score(atoms,a,z,q,target,"initial",time.perf_counter()-started,0,request)]
    if decode_diagnostics is not None:
        records[0]["decode_diagnostics"]=decode_diagnostics
    chosen=proposal.get("reconstruction_methods",METHODS[1:])
    if not chosen or any(method not in METHODS[1:] for method in chosen) or len(set(chosen))!=len(chosen):
        raise ValueError("Expected a nonempty subset of supported reconstruction methods")
    for method in chosen:
        now=time.perf_counter()
        feedback_mode=proposal.get("feedback_mode","direct")
        if a is None:b,e=None,0
        elif feedback_mode=="direct":b,e=ev.refine(atoms,a,z,q,method,budget,seed)
        else:
            from conditional_node_field_graph_generator.experiments.molecular_nsppk_raw_condition import raw_search_result,load_feedback_critic
            critic=load_feedback_critic(proposal["feedback_critic"])
            rep=raw_search_result(ev,atoms,a,z,q,method,budget,seed,feedback_mode=feedback_mode,critic=critic,
                                  critic_scale=proposal["feedback_scale"],direct_fraction=proposal.get("feedback_direct_fraction",.5))
            b,e=rep.adjacency,rep.evaluated
        records.append(ev.score(atoms,b,z,q,target,method,time.perf_counter()-now,e,request))
        if "feedback_mode" in proposal:
            records[-1]["feedback_mode"]=feedback_mode
            if feedback_mode!="direct":
                records[-1]["feedback_scale"]=proposal["feedback_scale"]
                records[-1]["feedback_direct_fraction"]=proposal.get("feedback_direct_fraction",.5)
    return records


def run(cohort,output,*,size,targets,draws,budget,epochs,proposal_steps,head_steps,sampling_steps,workers,seed,warm_steps=(20,),mask_sweep=False,fixed_head_sweep=False,graph_dim=64,node_dim=32,field_sigma=.2,checkpoint=None,fixed_head_only=False,normalize_node_inputs=True,
        inventory_mode="raw_ridge",cycle_mode=None,rank_decoder_sweep=False,
        joint_count_alpha=None,proposal_aware_steps=0,compare_gaussian_refiner=False,
        typed_decoder_steps=0,compare_clean_typed=False,hard_rank_only=False,
        exact_nsppk_counts=False,additive_node_dim=0,additive_projection_sweep=False,residual_proposal_steps=0,joint_decoder_sweep=False,save_proposal_packets=True,root_dictionary_proposal=False,root_prior_weight=10.,evaluate_variants=None,
        root_surrogate_steps=0,root_surrogate_strengths=(.3,1.),typed_refined_training=False,reuse_components=None):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    manifest=read_json_gz(cohort);train=executor_map(parse_case,manifest["train"][:size],workers)
    query=executor_map(parse_case,manifest["targets"][:targets],workers)
    assert len(train)==size and len(query)==targets
    assert not set(executor_map(scaffold_group,train,workers))&set(executor_map(scaffold_group,query,workers))
    if additive_node_dim:
        if checkpoint is not None and reuse_components is None:
            raise ValueError("Additive checkpoint reuse requires its saved component schema.")
        raw=AdditiveRawFeatures(train,workers,local_dim=node_dim,root_dim=additive_node_dim,seed=seed,keep_roots=root_dictionary_proposal or bool(root_surrogate_steps))
        raw.condition_only(query)
    else:
        raw=RawFeatures(train[0],workers);raw.ensure(train+query)
    train_graphs=[typed_graph(c.atoms,c.adjacency) for c in train]
    for c,g in zip(train,train_graphs):g.graph["nsppk_cache_key"]=c.smiles
    field=ConditionalNodeFieldGenerator(latent_embedding_dimension=64,number_of_transformer_layers=2,
        transformer_attention_head_count=4,transformer_dropout=.05,maximum_epochs=epochs,batch_size=64,
        train_on_all_examples=True,enable_early_stopping=False,restore_best_checkpoint=False,
        sampling_steps=sampling_steps,training_num_workers=0,node_field_mode="baseline",
        node_field_sigma=field_sigma,normalize_node_inputs=normalize_node_inputs,
        sampling_step_size=.05*(field_sigma/.2)**2,
        artifact_root_dir=str(output/"field"),verbose=False)
    generator=ConditionalNodeFieldGraphGenerator(graph_vectorizer=CachedKernel(raw,"graph"),
        node_graph_vectorizer=CachedKernel(raw,"node"),conditional_node_generator_model=field,
        graph_decoder=ConditionalNodeFieldGraphDecoder(verbose=False,n_jobs=1,adjacency_time_limit_seconds=4),
        node_embedding_svd_dimension=node_dim,graph_embedding_svd_dimension=graph_dim,use_embedding_svd=not bool(additive_node_dim),
        use_feasibility_filtering=False,verbose=False)
    torch.manual_seed(seed);np.random.seed(seed)
    t=time.perf_counter();generator.fit(train_graphs,ckpt_path=str(checkpoint) if checkpoint else None)
    print(f"NodeField fit {size:,} graphs {time.perf_counter()-t:.1f}s",flush=True)
    digest=hashlib.sha256("\n".join(c.smiles for c in train).encode())
    digest.update(field._proposal_scaler_signature().numpy().tobytes())
    if additive_node_dim:
        for svd in (raw.node_kernel.local_svd,raw.node_kernel.root_svd):
            digest.update(np.asarray(svd.components_,dtype="<f8").tobytes())
    schema=dict(train_size=size,seed=seed,node_dim=node_dim,additive_node_dim=additive_node_dim,
                graph_dim=graph_dim,field_sigma=field_sigma,normalize_node_inputs=normalize_node_inputs,digest=digest.hexdigest())
    if reuse_components is not None:
        from conditional_node_field_graph_generator.conditional_mixture_proposal import ConditionalMixtureProposal
        from conditional_node_field_graph_generator.proposal_reconstruction import ProposalReconstructionHead
        prior=Path(reuse_components)
        if json.loads((prior/"component-schema.json").read_text())!=schema:
            raise ValueError("Saved components have a different training/scaler representation schema.")
        stored=torch.load(prior/"baseline-proposal.pt",map_location="cpu",weights_only=True)
        proposal=ConditionalMixtureProposal(**stored["config"]);proposal.load_state_dict(stored["state"])
        proposal=proposal.to(next(field.model.parameters()).device)
        stored=torch.load(prior/"baseline-topology-head.pt",map_location="cpu",weights_only=True)
        head=ProposalReconstructionHead(**stored["config"]);head.load_state_dict(stored["state"])
        head=head.to(next(field.model.parameters()).device)
        print("Verified and reused the fitted conditional mixture and topology head",flush=True)
    else:
        proposal,_=generator.fit_mixture_proposals(train_graphs,components=64,hidden_dim=64,layers=2,
                  heads=4,steps=proposal_steps,batch_size=64,seed=seed+3)
        print("Maintained conditional mixture fitted",flush=True)
        head,_,_=generator.fit_proposal_reconstruction(train_graphs,proposal,hidden_dim=64,layers=2,
                  heads=4,steps=head_steps,batch_size=64,seed=seed+4)
        print("Maintained proposal topology/semantic head fitted",flush=True)
    (output/"component-schema.json").write_text(json.dumps(schema,indent=2)+"\n")
    # Preserve the exact fitted neural coordinate transform for later
    # independent energy and decoder replay. The checkpoint itself stores
    # network weights, not these fitted preprocessing scalers.
    with (output/"field-scaler-coordinates.pkl").open("wb") as f:
        cloudpickle.dump((field.x_scaler,field.y_scaler,field._proposal_scaler_signature()),f)

    for name,model in (("baseline-proposal",proposal),("baseline-topology-head",head)):
        torch.save(dict(config=model.get_config(),state={k:v.detach().cpu() for k,v in model.state_dict().items()}),output/f"{name}.pt")
    # Learn inventory solely from the training graph descriptors. All query
    # counts/atom quotas are predictions, not the actual target inventory.
    qraw=raw.graph_rows(query).toarray().astype(np.float32)
    inv_head=InventoryHead(inventory_mode,workers,seed).fit(raw.graph_rows(train),np.stack([inventory(c) for c in train]))
    predictions=inv_head.predict(qraw)
    pred_counts=[discrete_inventory(p) for p in predictions]
    ranks=None
    if joint_count_alpha is not None:
        head_counts=CountHead(joint_count_alpha).fit(raw.graph_rows(train),np.stack([np.r_[inventory(c),cycle_rank(c)] for c in train]))
        joint_pred=head_counts.predict(qraw)
        predictions=joint_pred[:,:-1];ranks=joint_pred[:,-1]
        pred_counts=[discrete_inventory(p) for p in predictions]
    elif cycle_mode is not None:
        ranks=CycleRankHead(cycle_mode,seed,workers).fit(raw.graph_rows(train),np.array([cycle_rank(c) for c in train])).predict(qraw)
        pred_counts=[(n,atoms,round_count_distribution(p[1+len(ELEMENTS):],min(n*(n-1)//2,n-1+int(rank))))
                     for (n,atoms,bonds),p,rank in zip(pred_counts,predictions,ranks)]
    if exact_nsppk_counts:
        count_n,count_e,ranks=exact_graph_counts(qraw)
        if np.any(count_n<6) or np.any(count_n>20):raise ValueError("Conditioned population outside molecular cohort.")
        pred_counts=[(int(n),project_integer_counts(p[1:1+len(ELEMENTS)],n),
                      project_integer_counts(p[1+len(ELEMENTS):],e)) for p,n,e in zip(predictions,count_n,count_e)]
        predictions=np.stack([np.r_[n,a,b] for n,a,b in pred_counts])
    if rank_decoder_sweep and ranks is None:
        raise ValueError("Rank decoder sweep requires a condition-derived cycle rank.")
    q_repeat=np.repeat(qraw,draws,axis=0);inv_repeat=np.repeat(predictions,draws,axis=0)
    ns=np.repeat([x[0] for x in pred_counts],draws)
    es=np.repeat([int(x[2].sum()) for x in pred_counts],draws)
    conditions=GraphConditioningBatch(graph_embeddings=generator._compress_graph_embeddings(q_repeat),
                                      node_counts=ns,edge_counts=es)
    additive_orig=None;additive_opts={}
    if additive_node_dim:
        additive_orig=raw.root_projection(q_repeat)
        indices=np.arange(node_dim,node_dim+additive_node_dim)
        scaled_sum=additive_orig*field.x_scaler.scale_[indices][None,:]+ns[:,None]*field.x_scaler.min_[indices][None,:]
        additive_opts=dict(additive_feature_indices=indices,additive_sum_target=scaled_sum.astype(np.float32))
    elif additive_projection_sweep:raise ValueError("Additive projection requires an additive node representation.")
    train_node,_=generator.encode(train_graphs)
    standardizer=StandardScaler().fit(np.concatenate(train_node))
    standardizer.scale_=np.maximum(standardizer.scale_,.05)
    # Real deployed generation API, with only a vector and inferred counts.
    batches={} if fixed_head_only else {
        "score_field":field.predict(conditions),
        "direct_mixture_head":field.predict_with_mixture_proposals(conditions,proposal,
             reconstruction_head=head,generator=torch.Generator().manual_seed(seed+5)),
    }
    # Hold the proposal and semantic heads fixed across warm-start steps.
    # Same seed makes the sequentially sampled starting embeddings identical.
    if fixed_head_sweep or mask_sweep:
        batches["score_field_masked"]=field.predict(conditions,preserve_conditioned_population=True)
    joint_modes=[]
    for step in (() if fixed_head_only else warm_steps):
        name=f"mixture_joint_{step}"
        batches[name]=field.predict_with_mixture_proposals(conditions,proposal,
                refinement_steps=step,generator=torch.Generator().manual_seed(seed+5))
        joint_modes.append(name)
        print(f"Field sampler warm-start {step} refinement steps generated",flush=True)
    if mask_sweep and not fixed_head_only:
        for step,eta in [(0,.05),(5,.05),(20,.05),(50,.05),(20,.01),(50,.01)]:
            name=f"mixture_masked_{step}"+("_eta001" if eta==.01 else "")
            batches[name]=field.predict_with_mixture_proposals(conditions,proposal,
                refinement_steps=step,refinement_step_size=eta*(field_sigma/.2)**2,preserve_proposal_mask=True,
                generator=torch.Generator().manual_seed(seed+5))
            joint_modes.append(name)
            print(f"Masked conditional warm-start: {step} steps, eta={eta}",flush=True)
    if fixed_head_sweep:
        for step,eta in [(0,.05),(1,.04),(5,.01),(20,.01),(50,.01)]:
            name=f"mixture_fixed_head_{step}"
            batches[name]=field.predict_with_mixture_proposals(conditions,proposal,
                refinement_steps=step,refinement_step_size=eta*(field_sigma/.2)**2,preserve_proposal_mask=True,
                reconstruction_head=head,generator=torch.Generator().manual_seed(seed+5))
            joint_modes.append(name)
            print(f"Same topology head, masked warm-start: {step} steps, eta={eta}",flush=True)
    if additive_projection_sweep:
        for step,eta in [(0,.05),(1,.04),(5,.01),(20,.01),(50,.01)]:
            name=f"additive_projected_{step}"
            batches[name]=field.predict_with_mixture_proposals(conditions,proposal,
                refinement_steps=step,refinement_step_size=eta,preserve_proposal_mask=True,
                reconstruction_head=head,generator=torch.Generator().manual_seed(seed+5),**additive_opts)
            joint_modes.append(name)
            print(f"Additive projected joint {step} steps",flush=True)
    surrogate=None;surrogate_logs={}
    if root_surrogate_steps:
        if not additive_node_dim or not additive_projection_sweep:
            raise ValueError("Root surrogate guidance requires additive representation and projection.")
        surrogate,surrogate_logs=fit_root_surrogate(generator,raw,train,steps=root_surrogate_steps,seed=seed+99)
        for strength in root_surrogate_strengths:
            guidance=RootSumGuidance(surrogate,q_repeat,strength)
            for step in (5,20):
                name=f"surrogate_mixture_{step}_g{strength:g}"
                batches[name]=field.predict_with_mixture_proposals(conditions,proposal,
                    refinement_steps=step,refinement_step_size=.01,preserve_proposal_mask=True,
                    reconstruction_head=head,joint_guidance=guidance,
                    generator=torch.Generator().manual_seed(seed+5),**additive_opts)
                joint_modes.append(name)
                print(f"Full raw root guidance {name}",flush=True)
        torch.save({k:v.detach().cpu() for k,v in surrogate.state_dict().items()},output/"root_surrogate.pt")
    dictionary_logs={}
    if root_dictionary_proposal:
        if not additive_node_dim or not additive_projection_sweep:
            raise ValueError("Root dictionary hybrid requires the additive node representation and projection sweep.")
        for name,prior in (("dictionary",None),("dictionary_prior",batches.get("mixture_fixed_head_0"))):
            if name.endswith("prior") and prior is None:continue
            static,diagnostic=field_root_proposal(raw,train,field,conditions,qraw,pred_counts,draws,seed+91,
                initial_batch=prior,prior_weight=0. if prior is None else root_prior_weight)
            modes=[("direct",0)] if prior is None else []
            modes += [("projected",0),("projected",5),("projected",20)]
            for mode,step in modes:
                variant=f"{name}_{mode}_{step}"
                batches[variant]=field.predict_with_mixture_proposals(conditions,static,
                    refinement_steps=step,refinement_step_size=.01,preserve_proposal_mask=True,
                    reconstruction_head=head,generator=torch.Generator().manual_seed(seed+5),
                    **(additive_opts if mode=="projected" else {}))
                dictionary_logs[variant]=diagnostic
                joint_modes.append(variant)
                print(f"{variant} joint steps, mean raw root residual {np.mean([d['root_sum_l2'] for d in diagnostic]):.3f}",flush=True)
    residual_logs={}
    if residual_proposal_steps:
        if not additive_node_dim:raise ValueError("Residual proposal requires additive node coordinates.")
        residual,loss=fit_residual_proposal(generator,raw,train_graphs,steps=residual_proposal_steps,seed=seed+81)
        residual_logs=dict(first100=float(np.mean(loss[:100])),last100=float(np.mean(loss[-100:])))
        batches["residual_direct"]=field.predict_with_mixture_proposals(conditions,residual,
            refinement_steps=0,preserve_proposal_mask=True,reconstruction_head=head,
            generator=torch.Generator().manual_seed(seed+5))
        for step in (0,1,5,20,50):
            name=f"residual_projected_{step}"
            batches[name]=field.predict_with_mixture_proposals(conditions,residual,
                refinement_steps=step,refinement_step_size=.01,preserve_proposal_mask=True,
                reconstruction_head=head,generator=torch.Generator().manual_seed(seed+5),**additive_opts)
            joint_modes.append(name)
            print(f"Residual proposal, projected joint {step} steps",flush=True)
        if surrogate is not None:
            for strength in root_surrogate_strengths:
                guidance=RootSumGuidance(surrogate,q_repeat,strength)
                for step in (5,20):
                    name=f"surrogate_residual_{step}_g{strength:g}"
                    batches[name]=field.predict_with_mixture_proposals(conditions,residual,
                        refinement_steps=step,refinement_step_size=.01,preserve_proposal_mask=True,
                        reconstruction_head=head,joint_guidance=guidance,
                        generator=torch.Generator().manual_seed(seed+5),**additive_opts)
                    joint_modes.append(name)
        torch.save({k:v.detach().cpu() for k,v in residual.state_dict().items()},output/"residual_proposal.pt")
        del residual
    refiner_logs={};refiner_for_typed=None
    if proposal_aware_steps:
        # Both refiners have the same starting weights, absolute-coordinate
        # architecture and number of updates. Only the corruption distribution
        # changes, isolating proposal-aware training from input normalization.
        modes=[("proposal_aware",.75)]
        if compare_gaussian_refiner:modes.insert(0,("gaussian_refiner",0.))
        for name,fraction in modes:
            refiner,losses=fit_proposal_aware_joint_field(generator,proposal,train_graphs,
                steps=proposal_aware_steps,batch_size=64,seed=seed+51,
                proposal_fraction=fraction,normalize_node_inputs=False,
                additive_indices=(indices if additive_projection_sweep else None))
            refiner_logs[name]=dict(first100=float(np.mean(losses[:100])),last100=float(np.mean(losses[-100:])),
                                    proposal_fraction=fraction)
            for step in (1,5,20,50):
                variant=f"{name}_{step}"
                batches[variant]=field.predict_with_mixture_proposals(conditions,proposal,
                    refinement_steps=step,refinement_step_size=.01,preserve_proposal_mask=True,
                    reconstruction_head=head,joint_score_model=refiner,
                    generator=torch.Generator().manual_seed(seed+5))
                joint_modes.append(variant)
                print(f"{name}: {step} conditional joint steps",flush=True)
                if additive_projection_sweep and name=="proposal_aware":
                    projected=f"additive_proposal_aware_{step}"
                    batches[projected]=field.predict_with_mixture_proposals(conditions,proposal,
                        refinement_steps=step,refinement_step_size=.01,preserve_proposal_mask=True,
                        reconstruction_head=head,joint_score_model=refiner,
                        generator=torch.Generator().manual_seed(seed+5),**additive_opts)
                    joint_modes.append(projected)
            torch.save({k:v.detach().cpu() for k,v in refiner.state_dict().items()},output/f"{name}.pt")
            if name=="proposal_aware" and typed_refined_training:refiner_for_typed=refiner
            del refiner
    typed_outputs={};typed_logs={}
    if typed_decoder_steps:
        training,qscale=prepare_training(generator,proposal,raw,train,train_graphs,seed=seed+69)
        modes=[("typed_proposal",.75)]
        if compare_clean_typed:modes.insert(0,("typed_clean",0.))
        if typed_refined_training:modes.append(("typed_refined",.75))
        bases=[x for x in ("mixture_fixed_head_0","proposal_aware_5","proposal_aware_20","additive_projected_0","additive_projected_20",
                              "additive_proposal_aware_5","additive_proposal_aware_20","dictionary_projected_0","dictionary_prior_projected_5","residual_projected_5") if x in batches]
        if not bases:raise ValueError("Typed decoder comparison requires fixed topology head baseline.")
        for name,fraction in modes:
            actual_training=training
            if name=="typed_refined":
                actual_training,_=prepare_training(generator,proposal,raw,train,train_graphs,seed=seed+69,
                    joint_score_model=refiner_for_typed,refined_steps=(5,20),
                    additive_indices=indices if additive_projection_sweep else None)
            typed,loss=fit_typed_decoder(actual_training,device=next(field.model.parameters()).device,
                     steps=typed_decoder_steps,batch_size=64,seed=seed+70,proposal_fraction=fraction)
            if name=="typed_refined":del actual_training
            typed_logs[name]=dict(first100=float(np.mean(loss[:100])),last100=float(np.mean(loss[-100:])),proposal_fraction=fraction)
            for base in bases:
                new=f"{name}_{base}"
                typed_outputs[new]=predict_typed(typed,qscale,batches[base],field,q_repeat)
                batches[new]=batches[base]
                print(f"{name} decoder on {base} node set",flush=True)
            torch.save({k:v.detach().cpu() for k,v in typed.state_dict().items()},output/f"{name}.pt")
            del typed
        del training,qscale
    baseline_z=None;masked_baseline_z=None;fixed_head_baseline=None
    if "mixture_joint_0" in batches:
        baseline_z=[standardizer.transform(z) for z in batches["mixture_joint_0"].node_embeddings_list]
    if "mixture_masked_0" in batches:
        masked_baseline_z=[standardizer.transform(z) for z in batches["mixture_masked_0"].node_embeddings_list]
    if "mixture_fixed_head_0" in batches:
        fixed_head_baseline=[standardizer.transform(z) for z in batches["mixture_fixed_head_0"].node_embeddings_list]
    tasks=[]
    surrogate_diagnostics={}
    if surrogate is not None:
        device=next(surrogate.parameters()).device
        with torch.no_grad():
            for name,batch in batches.items():
                err=[]
                for k,z in enumerate(batch.node_embeddings_list):
                    x=torch.as_tensor(field.x_scaler.transform(np.asarray(z)),device=device,dtype=torch.float32)
                    v=surrogate(x).sum(0).cpu().numpy()
                    err.append(float(np.linalg.norm(v-q_repeat[k])/max(np.linalg.norm(q_repeat[k]),1e-12)))
                surrogate_diagnostics[name]=err
    variant_names=[]
    if evaluate_variants is not None:
        if not set(evaluate_variants)<=set(batches):
            raise ValueError(f"Unknown requested variants: {set(evaluate_variants)-set(batches)}")
        eval_batches={v:batches[v] for v in evaluate_variants}
    else:eval_batches=batches
    for variant,batch in eval_batches.items():
        hard_rank=rank_decoder_sweep and (variant.startswith(("mixture_fixed_head","proposal_aware","gaussian_refiner","typed_","additive_","residual_","dictionary_","surrogate_")) or variant=="score_field_masked")
        if not hard_rank_only or not hard_rank:variant_names.append(variant)
        if hard_rank:variant_names.append(variant+"_exact_rank")
        joint_modes_here=[]
        if joint_decoder_sweep and ranks is not None and variant in (
            "mixture_fixed_head_0","additive_projected_0","residual_projected_0","dictionary_projected_0","dictionary_prior_projected_0",
            "typed_proposal_mixture_fixed_head_0","typed_proposal_proposal_aware_20",
            "typed_proposal_additive_projected_0"):
            joint_modes_here=["hard_inventory","soft_inventory"]
            variant_names.extend(variant+"_joint_"+mode+"_exact_rank" for mode in joint_modes_here)
        for k in range(len(q_repeat)):
            i=k//draws
            packed=package_prediction(batch,field,k,q_repeat[k],inv_repeat[k],standardizer,
                                      None if ranks is None else ranks[i],typed_override=typed_outputs.get(variant))
            displacement=None
            reference=(fixed_head_baseline if variant.startswith(("mixture_fixed_head","proposal_aware","gaussian_refiner","additive_","residual_","dictionary_","surrogate_"))
                       else masked_baseline_z if variant.startswith("mixture_masked") else baseline_z)
            if reference is not None and variant in joint_modes and len(packed["z"])==len(reference[k]) and len(packed["z"]):
                cost=((packed["z"][:,None]-reference[k][None,:])**2).mean(-1)
                a,b=linear_sum_assignment(cost);displacement=float(cost[a,b].mean())
            additive_error=None
            if additive_orig is not None:
                predicted_sum=np.asarray(batch.node_embeddings_list[k])[:,node_dim:node_dim+additive_node_dim].sum(0)
                additive_error=float(np.linalg.norm(predicted_sum-additive_orig[k])/max(np.linalg.norm(additive_orig[k]),1e-12))
            req=dict(train_size=size,target_id=i,draw=k%draws,variant=variant,task="nodefield_vector_only",
                additive_sum_relative_l2=additive_error,
                surrogate_sum_relative_l2=None if variant not in surrogate_diagnostics else surrogate_diagnostics[variant][k],
                target_smiles=query[i].smiles,target_n=len(query[i].atoms),predicted_n=int(ns[k]),
                predicted_edges=int(es[k]),active_n=int(packed["active_n"]),warm_displacement_mse=displacement,
                predicted_cycle_rank=None if ranks is None else int(ranks[i]))
            if variant in dictionary_logs:req.update(dictionary_logs[variant][k])
            if not hard_rank_only or not hard_rank:tasks.append((packed,query[i],req))
            if hard_rank:
                exact=dict(packed,required_edges=packed["edge_target"])
                tasks.append((exact,query[i],dict(req,variant=variant+"_exact_rank")))
            for mode in joint_modes_here:
                exact=dict(packed,joint_decode_mode=mode,required_edges=packed["edge_target"])
                tasks.append((exact,query[i],dict(req,variant=variant+"_joint_"+mode+"_exact_rank")))
    # Same fitted feasibility stack as in the direct-proposal benchmark.
    from conditional_node_field_graph_generator.extensions.demo.pipeline import build_graph_generator
    fe=build_graph_generator(maximum_epochs=1,feasibility_parallel=True,
        feasibility_backend="loky",feasibility_n_jobs=workers,decoder_n_jobs=1,verbose=0).feasibility_estimator
    if fe is None:raise RuntimeError("Existing feasibility stack unavailable")
    with parallel_config(backend="loky",inner_max_num_threads=1):fe.fit(train_graphs)
    fe.set_parallel(False)
    for estimator in fe.feasibility_estimators:
        if hasattr(estimator,"n_jobs"):estimator.n_jobs=1
        if hasattr(estimator,"backend"):estimator.backend="threading"
    ev=FieldEvaluation(raw,generator.node_embedding_svd_,standardizer,fe,{c.smiles for c in train})
    variant_names=tuple(variant_names)
    graph_effective_dim=int(generator.graph_embedding_effective_dimension_)
    additive_identity_error=None if not additive_node_dim else raw.identity_error
    additive_projected_identity_error=None if not additive_node_dim else raw.projected_identity_error
    del batches,field,generator,head,proposal,raw,train_node,train_graphs,train
    import gc;gc.collect()
    if torch.backends.mps.is_available():torch.mps.empty_cache()
    path=output/".field_eval.pkl"
    with path.open("wb") as f:cloudpickle.dump(ev,f)
    if save_proposal_packets:
        with (output/"proposal-packets.pkl").open("wb") as f:
            cloudpickle.dump(dict(tasks=tasks,size=size,targets=[q.smiles for q in query],draws=draws,variants=variant_names,
                                  seed=seed,budget=budget,condition="raw NSPPK only"),f)
    import psutil
    eval_workers=max(1,min(workers,len(tasks),int(max(1,psutil.virtual_memory().available-2*1024**3)//(450*1024**2+2*path.stat().st_size))))
    print(f"Actual NodeField evaluation: {len(tasks)} requests in {eval_workers} processes",flush=True)
    rows=[];now=time.perf_counter()
    try:
        with parallel_config(backend="loky",inner_max_num_threads=1):
            if eval_workers==1:stream=(evaluate_field_request(ev,p,t,r,budget,seed+r["target_id"]*draws+r["draw"]) for k,(p,t,r) in enumerate(tasks))
            else:stream=Parallel(n_jobs=eval_workers,batch_size=1,return_as="generator_unordered",
                      initializer=initialize_model,initargs=(str(path.resolve()),))(
                delayed(evaluate_full_field)(p,t,r,budget,seed+r["target_id"]*draws+r["draw"]) for k,(p,t,r) in enumerate(tasks))
            for done,result in enumerate(stream,1):
                rows.extend(result)
                if done%8==0 or done==len(tasks):print(f"field {done}/{len(tasks)} in {time.perf_counter()-now:.1f}s",flush=True)
                if done%64==0 or done==len(tasks):
                    # Local progress archive; never include incomplete rows in
                    # the validated experiment summaries.
                    write_json_gz(output/"partial-field.json.gz",dict(metadata=dict(train_size=size,
                        targets=[q.smiles for q in query],draws=draws,variants=variant_names,methods=METHODS,
                        expected_requests=len(tasks),complete_requests=done,budget=budget,seed=seed),rows=rows))
    finally:
        if save_proposal_packets:path.replace(output/"evaluation-model.pkl")
        else:path.unlink(missing_ok=True)
    rows.sort(key=lambda r:(r["target_id"],r["draw"],r["variant"],r["method"]))
    meta=dict(train_size=size,epochs=epochs,proposal_steps=proposal_steps,head_steps=head_steps,sampling_steps=sampling_steps,
              targets=[x.smiles for x in query],draws=draws,variants=variant_names,methods=METHODS,seed=seed,warm_steps=list(warm_steps),mask_sweep=mask_sweep,
              budget=budget,workers=workers,evaluation_workers=eval_workers,inventory_head=inventory_mode,cycle_rank_head=cycle_mode,rank_decoder_sweep=rank_decoder_sweep,joint_count_alpha=joint_count_alpha,
              refiner_training=refiner_logs,proposal_aware_steps=proposal_aware_steps,
              typed_decoder_training=typed_logs,typed_decoder_steps=typed_decoder_steps,hard_rank_only=hard_rank_only,
              typed_refined_training=typed_refined_training,
              exact_nsppk_counts=exact_nsppk_counts,additive_node_dim=additive_node_dim,
              additive_projection_sweep=additive_projection_sweep,graph_effective_dim=graph_effective_dim,
              additive_identity_error=additive_identity_error,additive_projected_identity_error=additive_projected_identity_error,
              residual_proposal_training=residual_logs,residual_proposal_steps=residual_proposal_steps,
              joint_decoder_sweep=joint_decoder_sweep,root_dictionary_proposal=root_dictionary_proposal,root_prior_weight=root_prior_weight,
              root_surrogate_training=surrogate_logs,root_surrogate_steps=root_surrogate_steps,
              fixed_head_sweep=fixed_head_sweep,fixed_head_only=fixed_head_only,graph_dim=graph_dim,node_dim=node_dim,field_sigma=field_sigma,
              checkpoint_name=Path(checkpoint).name if checkpoint else None,paired_decoder_seed=True,
              normalize_node_inputs=normalize_node_inputs,
              field_mode="baseline",user_condition="raw NSPPK descriptor only")
    if "exclusion_targets" in manifest:meta["exclusion_targets"]=manifest["exclusion_targets"]
    assert len(rows)==len(tasks)*len(METHODS)
    write_json_gz(output/f"field-{size}.json.gz",dict(metadata=meta,rows=rows))
    (output/"partial-field.json.gz").unlink(missing_ok=True)
    print(f"COMPLETE NodeField {size:,} training: {len(rows)} measured outputs",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort",type=Path,default=Path(".artifacts/molecular_nsppk_conditioning/cohort.json.gz"))
    p.add_argument("--output",type=Path,default=Path(".artifacts/molecular_nsppk_full_field"))
    p.add_argument("--size",type=int,default=4000);p.add_argument("--targets",type=int,default=16)
    p.add_argument("--draws",type=int,default=2);p.add_argument("--budget",type=int,default=64)
    p.add_argument("--epochs",type=int,default=16);p.add_argument("--proposal-steps",type=int,default=1200)
    p.add_argument("--head-steps",type=int,default=700);p.add_argument("--sampling-steps",type=int,default=75)
    p.add_argument("--workers",type=int,default=os.cpu_count() or 1);p.add_argument("--seed",type=int,default=914)
    p.add_argument("--warm-steps",type=int,nargs="+",default=[0,5,20,50])
    p.add_argument("--mask-sweep",action="store_true")
    p.add_argument("--fixed-head-sweep",action="store_true")
    p.add_argument("--fixed-head-only",action="store_true")
    p.add_argument("--checkpoint",type=Path,default=None)
    p.add_argument("--graph-dim",type=int,default=64)
    p.add_argument("--node-dim",type=int,default=32)
    p.add_argument("--field-sigma",type=float,default=.2)
    p.add_argument("--no-node-input-normalization",action="store_true")
    p.add_argument("--inventory-mode",choices=["raw_ridge","absolute_ridge"],default="raw_ridge")
    p.add_argument("--cycle-mode",choices=["direction_ridge","raw_ridge","raw_logistic","raw_forest"],default=None)
    p.add_argument("--rank-decoder-sweep",action="store_true")
    p.add_argument("--joint-count-alpha",type=float,default=None)
    p.add_argument("--proposal-aware-steps",type=int,default=0)
    p.add_argument("--compare-gaussian-refiner",action="store_true")
    p.add_argument("--typed-decoder-steps",type=int,default=0)
    p.add_argument("--compare-clean-typed",action="store_true")
    p.add_argument("--typed-refined-training",action="store_true")
    p.add_argument("--reuse-components",type=Path,default=None)
    p.add_argument("--hard-rank-only",action="store_true")
    p.add_argument("--exact-nsppk-counts",action="store_true")
    p.add_argument("--additive-node-dim",type=int,default=0)
    p.add_argument("--additive-projection-sweep",action="store_true")
    p.add_argument("--residual-proposal-steps",type=int,default=0)
    p.add_argument("--joint-decoder-sweep",action="store_true")
    p.add_argument("--no-save-packets",action="store_true")
    p.add_argument("--root-dictionary-proposal",action="store_true")
    p.add_argument("--root-prior-weight",type=float,default=10.)
    p.add_argument("--evaluate-variants",nargs="+",default=None)
    p.add_argument("--root-surrogate-steps",type=int,default=0)
    p.add_argument("--root-surrogate-strengths",type=float,nargs="+",default=[.3,1.])
    a=p.parse_args();torch.set_num_threads(a.workers)
    run(a.cohort,a.output,size=a.size,targets=a.targets,draws=a.draws,budget=a.budget,epochs=a.epochs,
        proposal_steps=a.proposal_steps,head_steps=a.head_steps,sampling_steps=a.sampling_steps,workers=a.workers,seed=a.seed,warm_steps=a.warm_steps,mask_sweep=a.mask_sweep,
        fixed_head_sweep=a.fixed_head_sweep or a.fixed_head_only,graph_dim=a.graph_dim,node_dim=a.node_dim,field_sigma=a.field_sigma,
        checkpoint=a.checkpoint,fixed_head_only=a.fixed_head_only,
        normalize_node_inputs=not a.no_node_input_normalization,inventory_mode=a.inventory_mode,
        cycle_mode=a.cycle_mode,rank_decoder_sweep=a.rank_decoder_sweep,
        joint_count_alpha=a.joint_count_alpha,proposal_aware_steps=a.proposal_aware_steps,
        compare_gaussian_refiner=a.compare_gaussian_refiner,typed_decoder_steps=a.typed_decoder_steps,
        compare_clean_typed=a.compare_clean_typed,hard_rank_only=a.hard_rank_only,
        exact_nsppk_counts=a.exact_nsppk_counts,additive_node_dim=a.additive_node_dim,
        additive_projection_sweep=a.additive_projection_sweep,residual_proposal_steps=a.residual_proposal_steps,
        joint_decoder_sweep=a.joint_decoder_sweep,save_proposal_packets=not a.no_save_packets,
        root_dictionary_proposal=a.root_dictionary_proposal,root_prior_weight=a.root_prior_weight,
        evaluate_variants=a.evaluate_variants,root_surrogate_steps=a.root_surrogate_steps,
        root_surrogate_strengths=a.root_surrogate_strengths,typed_refined_training=a.typed_refined_training,reuse_components=a.reuse_components)
