"""Matched graph reconstruction of learned unordered node-set proposals."""
from __future__ import annotations
import argparse,shutil,time,hashlib
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.experiments.molecular_joint_set_generator import ConditionalJointSet,slot_labels,load_frozen
from conditional_node_field_graph_generator.experiments.molecular_absolute_count_curve import project_integer_counts
from conditional_node_field_graph_generator.domains.molecular_features import ELEMENTS
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import read_json_gz,write_json_gz,parse_case,typed_graph
from conditional_node_field_graph_generator.experiments.run_molecular_nodefield_conditioning import METHODS
from conditional_node_field_graph_generator.experiments.molecular_nsppk_worker import initialize_model,evaluate_full_field

def setup_cases(source,cohort,ev,head,draws,matched,capacity=20):
    if matched:
        with (source/'proposal-packets.pkl').open('rb') as f:data=load_trusted_artifact(f)
        targets={}
        for p,t,r in data['tasks']:
            if r['variant']=='typed_proposal_mixture_fixed_head_0_exact_rank':
                i=int(r['target_id'])
                info=dict(q=np.asarray(p['q'],np.float32),n=len(p['atoms']),e=int(p['edge_target']),
                          counts=np.asarray(p['atom_inventory'],int),bonds=np.asarray(p['bonds'],int),target=t)
                if i in targets:
                    assert np.array_equal(targets[i]['counts'],info['counts'])
                targets[i]=info
        cases=[targets[i] for i in range(len(data['targets']))]
        assert [i['target'].smiles for i in cases]==data['targets']
        return cases,int(data['seed'])
    m=read_json_gz(cohort)
    if capacity>20:
        from conditional_node_field_graph_generator.experiments.molecular_size_cohort import parse_large
        targets=[parse_large(s,max_size=capacity) for s in m['targets']]
    else:targets=[parse_case(s) for s in m['targets']]
    if any(t is None for t in targets):raise ValueError('Invalid molecule or target exceeds learned slot capacity')
    from conditional_node_field_graph_generator.nsppk_features import fast_graph_transform
    q=fast_graph_transform([typed_graph(t.atoms,t.adjacency) for t in targets],ev.raw.graph_kernel).toarray()
    inv=head.predict(q);cases=[]
    for t,v,p in zip(targets,q,inv):
        n=int(v[0]);e=int(v[1]/2)
        count=project_integer_counts(p[1:1+len(ELEMENTS)],n);bonds=project_integer_counts(p[1+len(ELEMENTS):-1],e)
        cases.append(dict(q=v.astype(np.float32),n=n,e=e,counts=count,bonds=bonds,target=t))
    return cases,914

def packet(z,case,decoder,qscaled,scale,bias,capacity):
    n,e=case['n'],case['e'];mask=torch.arange(capacity)[None]<n
    assert z.shape[1]==capacity
    x=z*scale+bias
    atom,degree,probs=decoder.predict(x,qscaled,mask)
    p=atom[0,:n].cpu().numpy();desired=np.repeat(np.arange(len(case['counts'])),case['counts'])
    i,j=linear_sum_assignment(-np.log(np.maximum(p[:,desired],1e-9)))
    atoms=np.empty(n,int);atoms[i]=desired[j];u,v=np.triu_indices(n,1)
    return dict(atoms=atoms,z=z[0,:n].cpu().numpy().astype(np.float32),q=case['q'],
                prob=probs[0,u,v].cpu().numpy(),degree=degree[0,:n].cpu().numpy(),
                edge_target=e,required_edges=e,bonds=case['bonds'],active_n=n,atom_prob=p,atom_inventory=case['counts'])

def load_residual(source,device):
    from conditional_node_field_graph_generator.experiments.molecular_residual_proposal import ResidualMixtureProposal
    from conditional_node_field_graph_generator.conditional_node_field_generator import ConditionalNodeFieldModule
    sd=torch.load(source/'residual_proposal.pt',map_location=device,weights_only=True)
    model=ResidualMixtureProposal(96,2050,components=64,hidden_dim=64,layers=2,heads=4,
        additive_indices=sd['additive_indices'].cpu(),condition_to_sum=sd['condition_to_sum'].cpu(),bias=sd['sum_bias'].cpu(),mean_weight=.5)
    model.load_state_dict(sd,strict=True);model.eval()
    ck=torch.load(next((source/'field').glob('**/last.ckpt')),map_location='cpu',weights_only=False)
    field=ConditionalNodeFieldModule(**dict(ck['hyper_parameters']));field.load_state_dict(ck['state_dict'],strict=True);field.eval()
    return model,field

def run(source,scalers,model_dir,cohort,out,variants,draws,workers,budget,matched,residual_baseline,train_size=16000,decoder_path=None,variant_suffix="",codebook_path=None,codebook_blend=.60,refiner_dir=None,refiner_names=None,refiner_only=False,crop_inference=False,decode_policy="all_pairs",pretrain_cohort=None):
    source,model_dir,out=Path(source),Path(model_dir),Path(out);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    ev_path=source/'evaluation-model.pkl'
    with ev_path.open('rb') as f:ev=load_trusted_artifact(f)
    with (model_dir/'inventory-head.pkl').open('rb') as f:head,sig=load_trusted_artifact(f)
    decoder,xs,ys,scale,bias=load_frozen(source,scalers,ev,torch.device('cpu'))
    if decoder_path is not None:decoder.load_state_dict(torch.load(decoder_path,map_location='cpu',weights_only=True),strict=True);decoder.eval()
    if codebook_path is not None:
        from conditional_node_field_graph_generator.experiments.molecular_joint_set_codebook import support_project
        prototypes=np.load(codebook_path)
        if str(prototypes['training_signature'])!=sig:raise ValueError("Prototype signature mismatch")
        proto=torch.as_tensor(prototypes['prototypes']);proto_labels=torch.as_tensor(prototypes['labels'])
    qscale=np.maximum(np.abs(ys.data_min_[:-2]),np.abs(ys.data_max_[:-2]));qscale=np.where(qscale>0,qscale,1.)
    models={};model_metadata={}
    for name in variants:
        sd=torch.load(model_dir/f'{name}.pt',map_location='cpu',weights_only=True)
        if sd['training_signature']!=sig:raise ValueError("Checkpoint training signature mismatch.")
        if sd.get('kind')=='raw_allocation':
            from conditional_node_field_graph_generator.experiments.molecular_joint_raw_allocation import RawAllocationSet
            state=sd['state']
            net=RawAllocationSet(state['root_projection'],state['root_mean'],state['root_scale'],state['q_scale'],**sd['config'])
        else:net=ConditionalJointSet(**sd['config'])
        net.load_state_dict(sd['state'],strict=True)
        models[name]=net
        model_metadata[name+variant_suffix]=dict(step=sd.get('step'),kind=sd.get('kind','parallel_set'),training_signature=sd['training_signature'],model_config=sd['config'])
    capacities={net.capacity for net in models.values()}
    if len(capacities)!=1:raise ValueError('A matched variant comparison requires the same slot capacity')
    capacity=capacities.pop()
    if (capacity!=20 or crop_inference) and (residual_baseline or refiner_dir is not None):
        raise ValueError('Historical residual/refiner checkpoints require the original full 20-slot shape')
    if decode_policy not in ('all_pairs','adaptive'):raise ValueError(decode_policy)
    manifest=read_json_gz(cohort)
    cases,seed=setup_cases(source,cohort,ev,head,draws,matched,capacity)
    if any(c['n']>capacity for c in cases):raise ValueError('Requested population exceeds trained slot capacity')
    if train_size!=16000 or capacity>20 or pretrain_cohort is not None:
        assert len(manifest['train'])>=train_size
        if capacity>20:
            # Expanded checkpoints require the exact current training cohort,
            # and novelty must conservatively include any previous warm-start data.
            train=manifest['train'][:train_size]
            if hashlib.sha256('\n'.join(train).encode()).hexdigest()!=sig:
                raise ValueError('Pass the exact expanded training cohort and --train-size used by the checkpoint')
            ev.train_smiles=set(train)
            if manifest.get('previous_train_size'):
                pretrain_cohort=pretrain_cohort or manifest.get('previous_train_manifest')
                if pretrain_cohort is None:raise ValueError('Use --pretrain-cohort to audit novelty against warm-start training')
        else:ev.train_smiles={parse_case(s).smiles for s in manifest['train'][:train_size]}
        if pretrain_cohort is not None:
            prior=read_json_gz(pretrain_cohort)
            ev.train_smiles.update(prior['train'][:manifest.get('previous_train_size',len(prior['train']))])
        with (out/'evaluation-model.pkl').open('wb') as f:cloudpickle.dump(ev,f)
        ev_path=out/'evaluation-model.pkl'
    refiners={}
    if refiner_dir is not None:
        from conditional_node_field_graph_generator.experiments.molecular_learned_set_refiner import JointResidualRefiner
        summary_path=Path(refiner_dir)/'refiner-summary.json'
        if summary_path.is_file():
            import json
            summary=json.loads(summary_path.read_text())
            if summary.get('early_stopped'):refiner_names=[n for n in refiner_names if n in summary['completed_variants']]
        for name in refiner_names:
            ck=torch.load(Path(refiner_dir)/f'{name}.pt',map_location='cpu',weights_only=True)
            if ck['training_signature']!=sig:raise ValueError("Refiner signature mismatch")
            model=JointResidualRefiner(**ck['config']);model.load_state_dict(ck['state'],strict=True);model.eval();refiners[name]=model
    if residual_baseline:residual,field=load_residual(source,'cpu')
    else:residual=None
    local_dim=ev.raw.node_kernel.local_svd.components_.shape[0]
    tasks=[];start=time.perf_counter()
    for i,case in enumerate(cases):
        q=case['q'];n,e=case['n'],case['e'];c=case['counts']
        qscaled=torch.as_tensor(q[None]/qscale,dtype=torch.float32)
        goal=(ev.raw.node_kernel.graph_projection(q[None])[0]-n*ev.node_scaler.mean_[local_dim:])/ev.node_scaler.scale_[local_dim:]
        goal=torch.as_tensor(goal[None],dtype=torch.float32)
        nt=torch.as_tensor([n],dtype=torch.long);et=torch.as_tensor([e],dtype=torch.float32)
        counts=torch.as_tensor(c[None],dtype=torch.float32);slots=torch.as_tensor(slot_labels(c[None],n if crop_inference else capacity))
        for draw in range(draws):
            zlist=[];allocation_diagnostics={};raw_allocations={}
            with torch.no_grad():
                for name,net in models.items():
                    # Dropout provides small conditional diversity. The two
                    # compared networks use identical random seeds.
                    torch.manual_seed(seed+i*draws+draw);net.train()
                    if hasattr(net,'allocate'):
                        z,mask,root,_=net.allocate(qscaled,goal,nt,et,counts,slots,torch.as_tensor(q[None],dtype=torch.float32))
                        assert torch.allclose(root.sum(1),torch.as_tensor(q[None],dtype=torch.float32),rtol=1e-5,atol=1e-4)
                        qcheck=torch.as_tensor(q[None],dtype=torch.float32)
                        raw_allocations[name+variant_suffix]=root[0,:n].detach().cpu().numpy().astype(np.float32)
                        allocation_diagnostics[name+variant_suffix]=dict(raw_generated_root_sum_l2=float(torch.linalg.vector_norm(root.sum(1)-qcheck)/torch.linalg.vector_norm(qcheck)),
                            raw_generated_root_nonnegative=bool((root>=0).all()),
                            raw_generated_root_support_violations=int((root[...,torch.as_tensor(q==0)]>1e-6).sum()))

                    else:z,mask=net(qscaled,goal,nt,et,counts,slots)
                    net.eval()
                    if codebook_path is not None:z=support_project(z,mask,slots,goal,proto,proto_labels,blend=codebook_blend)
                    assert torch.allclose(z[0,:n,local_dim:].sum(0),goal[0],atol=2e-5,rtol=1e-5)
                    zlist.append((name+variant_suffix,z))
            if residual is not None:
                # Prior autoregressive residual mixture, exact same fitted
                # scaling, projected sum and five ordinary score-field steps.
                cond=torch.as_tensor(ys.transform(np.r_[q,n,e][None]),dtype=torch.float32)
                rawroot=ev.raw.node_kernel.graph_projection(q[None])[0]
                sum_scaled=torch.as_tensor((rawroot*xs.scale_[local_dim:]+n*xs.min_[local_dim:])[None],dtype=torch.float32)
                with torch.no_grad():
                    a=residual.sample(cond,np.array([n]),capacity=20,generator=torch.Generator().manual_seed(seed+i*draws+draw))
                for steps in (0,5):
                    torch.manual_seed(seed+i*draws+draw)
                    u=field.generate(cond,total_steps=steps,initial_embeddings=a.embeddings,initial_node_mask=a.presence_mask,
                               refinement_step_size=.01,additive_feature_indices=np.arange(local_dim,96),additive_sum_target=sum_scaled)
                    z=(u.detach()-bias)/scale;zlist.append((f'residual_previous_{steps}',z))
            if refiners:
                with torch.no_grad():
                    mask=torch.arange(20)[None]<n
                    new=[]
                    for ancestor,initial in zlist:
                        if ancestor=='residual_previous_5':continue
                        for rn,rf in refiners.items():
                            refined=rf(initial,qscaled,goal,nt,et,mask)
                            new.append((ancestor+'_'+rn,refined))
                    zlist=new if refiner_only else zlist+new
            for name,z in zlist:
                p=packet(z,case,decoder,qscaled,scale,bias,z.shape[1]);p["decode_policy"]=decode_policy
                if name in raw_allocations:p['raw_root_allocation']=raw_allocations[name]
                r=dict(train_size=train_size,target_id=i,draw=draw,variant=name,task='learned_joint_set',target_smiles=case['target'].smiles,
                       target_n=n,predicted_n=n,predicted_cycle_rank=e-n+1,**allocation_diagnostics.get(name,{}))
                tasks.append((p,case['target'],r))
        if (i+1)%16==0:print(f'Proposals {i+1}/{len(cases)} in {time.perf_counter()-start:.1f}s',flush=True)
    variants=list(dict.fromkeys(r['variant'] for _,_,r in tasks))
    m=read_json_gz(cohort)
    assert [c['target'].smiles for c in cases]==m['targets']
    meta=dict(train_size=train_size,targets=m['targets'],draws=draws,variants=variants,methods=METHODS,budget=budget,
              seed=seed,exclusion_targets=m.get('exclusion_targets',[]),capacity=capacity,crop_inference=crop_inference,decode_policy=decode_policy,user_condition='raw NSPPK vector; exact N/E inferred from vector',
              matched_previous_inventory=matched,model_metadata=model_metadata,codebook_blend=codebook_blend if codebook_path is not None else None)
    with (out/'proposal-packets.pkl').open('wb') as f:cloudpickle.dump(dict(tasks=tasks,size=train_size,targets=m['targets'],
        draws=draws,variants=variants,seed=seed,budget=budget,condition='raw NSPPK only'),f)
    if ev_path.resolve()!=(out/'evaluation-model.pkl').resolve():shutil.copy2(ev_path,out/'evaluation-model.pkl')
    rows=[];begin=time.perf_counter()
    print(f'{len(tasks)} graph reconstructions, {workers} workers',flush=True)
    with parallel_config(backend='loky',inner_max_num_threads=1):
        stream=Parallel(n_jobs=workers,return_as='generator_unordered',batch_size=1,initializer=initialize_model,
                        initargs=(str(ev_path.resolve()),))(
            delayed(evaluate_full_field)(p,t,r,budget,seed+r['target_id']*draws+r['draw']) for p,t,r in tasks)
        for k,rs in enumerate(stream,1):
            rows.extend(rs)
            if k%8==0 or k==len(tasks):print(f'Set reconstruction {k}/{len(tasks)} in {time.perf_counter()-begin:.1f}s',flush=True)
            if k%32==0:write_json_gz(out/'partial-field.json.gz',dict(metadata=dict(meta,complete_requests=k),rows=rows))
    rows.sort(key=lambda r:(r['variant'],r['target_id'],r['draw'],r['method']))
    write_json_gz(out/f'field-{train_size}.json.gz',dict(metadata=meta,rows=rows));(out/'partial-field.json.gz').unlink(missing_ok=True)
    print(f'COMPLETE {len(rows)} measured outcomes',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','scalers','model-dir','cohort','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--variants',nargs='+',default=['joint_set_base','joint_set_matched','joint_set_realizable'])
    p.add_argument('--draws',type=int,default=2);p.add_argument('--workers',type=int,default=9);p.add_argument('--budget',type=int,default=64)
    p.add_argument('--matched',action='store_true');p.add_argument('--residual-baseline',action='store_true')
    p.add_argument('--train-size',type=int,default=16000)
    p.add_argument('--decoder-path',type=Path);p.add_argument('--variant-suffix',default='');p.add_argument('--codebook-path',type=Path);p.add_argument('--codebook-blend',type=float,default=.60)
    p.add_argument('--refiner-dir',type=Path);p.add_argument('--refiner-names',nargs='+',default=['learned_refiner_matched','learned_refiner_realizable']);p.add_argument('--refiner-only',action='store_true');p.add_argument('--crop-inference',action='store_true');p.add_argument('--decode-policy',choices=['all_pairs','adaptive'],default='all_pairs');p.add_argument('--pretrain-cohort',type=Path)
    a=p.parse_args();run(a.source,a.scalers,a.model_dir,a.cohort,a.out,a.variants,a.draws,a.workers,a.budget,a.matched,a.residual_baseline,a.train_size,a.decoder_path,a.variant_suffix,a.codebook_path,a.codebook_blend,a.refiner_dir,a.refiner_names,a.refiner_only,a.crop_inference,a.decode_policy,a.pretrain_cohort)
