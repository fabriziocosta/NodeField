"""Train the typed graph head on observed and sampled node embeddings."""
from dataclasses import fields, replace
from numbers import Integral

import numpy as np
import torch

from nodefield.contracts import EncodedBatch
from nodefield.generation.joint_generation import predict_joint_nodes
from nodefield.training.node_matching import align_node_sets


def _bounded_batches(factory,limit):
    count=0
    output=[]
    for batch in factory():
        batch=batch.to("cpu")
        take=min(len(batch.q),limit-count)
        if take<1:
            break
        if take<len(batch.q):
            batch=EncodedBatch(**{f.name:(value[:take] if torch.is_tensor(value) else value)
                                    for f in fields(batch) if (value:=getattr(batch,f.name,None)) is not None})
        output.append(batch)
        count+=take
        if count==limit:
            break
    if not output:
        raise ValueError("Head adaptation requires nonempty encoded training batches")
    return output


def sampled_head_batches(model,batches,*,seed=914,verbose=0):
    """Encode actual inference-style node sets, with observed size for alignment.

    Use the same fitted context correction, distribution, count and type
    inputs as the normal generator. Do not decode edges or consult an oracle.
    Hungarian alignment carries labels and both adjacency axes to the
    sampled node coordinates. The frozen field never learns from this stage.
    """
    from tqdm.auto import tqdm
    result=[]
    scale=model.condition_scale
    if torch.is_tensor(scale):
        scale=scale.detach().cpu().numpy()
    for i,b in enumerate(tqdm(batches,desc="Sample training node sets",unit="batch",disable=not verbose)):
        raw=(b.raw_condition.numpy() if b.raw_condition is not None else
             b.q.numpy()*(1. if scale is None else np.asarray(scale)))
        draws=predict_joint_nodes(model.backbone,raw,b.node_counts.numpy(),b.edge_counts.numpy().astype(int),
            condition_scale=scale,inventory_counts=b.inventory.numpy().astype(int),
            additive_goal=None if b.goal is None else b.goal.numpy(),
            context_reconstruction=model.context if model.settings.generation.correct_context else "none",context_target=None if b.reverse_target is None else b.reverse_target.numpy(),
            device=str(model.device),draw_seed=seed+i,latent_noise=model.settings.generation.latent_noise,
            draw_dropout=model.settings.generation.draw_dropout)
        z=torch.zeros_like(b.nodes)
        for j,draw in enumerate(draws):
            z[j,:len(draw)]=torch.as_tensor(draw)
        _,labels,adjacency=align_node_sets(z,b.nodes,b.labels,b.adjacency,b.slots,b.node_counts,
                                        model.settings.training.type_weight,target_groups=b.target_groups)
        result.append(replace(b,nodes=z,labels=labels,adjacency=adjacency))
    return result


def mixed_head_batches(real,sampled,fraction,*,offset=0):
    """Balanced real/sample mixture with original per-update population."""
    for i,(a,b) in enumerate(zip(real,sampled,strict=True)):
        # Deterministic interleaving; half uses the same treatment as the
        # measured study, general fractions distribute sampled rows evenly.
        positions=torch.arange(len(a.q))
        if fraction==.5:
            select=(positions+i+offset)%2==1
        else:
            select=(torch.floor((positions+1)*fraction)>torch.floor(positions*fraction))
            if (i+offset)%2:select=select.flip(0)
        yield replace(a,nodes=torch.where(select[:,None,None],b.nodes,a.nodes),
                       labels=torch.where(select[:,None],b.labels,a.labels),
                       adjacency=torch.where(select[:,None,None],b.adjacency,a.adjacency))


def fit_head_on_samples(self,batches,*,steps=800,generated_fraction=.5,max_examples=4096,
                        learning_rate=2e-4,seed=None,validation_batches=None,verbose=0,sample_draws=1,
                        sample_refresh_interval=None):
    """Make a fitted graph head robust to the node field's actual predictions.

    Train only the typed graph head on a mixture of original encoded graphs
    and inference-style sampled node sets, with independently aligned true
    graph targets. All other fitted components remain unchanged. A bounded
    snapshot of training batches avoids re-sampling the field every epoch.
    Multiple independent draws per request enlarge the synthetic snapshot
    without changing the fraction or population of each optimizer batch.
    Set sample_refresh_interval to refresh the sampled training snapshot
    every that many optimizer updates, keeping the same optimizer and
    bounding memory to the current snapshot. Validation always remains
    a separate fixed snapshot. None retains the existing fixed-snapshot
    schedule.
    If a validation factory is supplied, calibrate a separate frozen mixture
    for validation; never fit the representation or generator on it.
    """
    if not callable(batches) or (validation_batches is not None and not callable(validation_batches)):
        raise ValueError("Provide repeatable encoded batch factories")
    for name,value in (("steps",steps),("max_examples",max_examples),("sample_draws",sample_draws)):
        if isinstance(value,bool) or not isinstance(value,Integral) or value<1:
            raise ValueError(f"{name} must be a positive integer")
    if sample_refresh_interval is not None and (isinstance(sample_refresh_interval,bool)
            or not isinstance(sample_refresh_interval,Integral) or sample_refresh_interval<1):
        raise ValueError("sample_refresh_interval must be a positive integer or None")
    if not 0<=generated_fraction<=1:
        raise ValueError("generated_fraction must be between zero and one")
    if learning_rate<=0:
        raise ValueError("learning_rate must be positive")
    prior_settings=self.settings
    seed=prior_settings.training.seed if seed is None else int(seed)
    real=_bounded_batches(batches,max_examples)
    refresh=sample_refresh_interval if generated_fraction else None
    if generated_fraction and refresh is None:
        # Preserve the historical first draw and use independent stable seeds
        # for additional draws. Each one is aligned to its real target.
        synthetic=[b for i in range(sample_draws) for b in sampled_head_batches(
            self,real,seed=seed+i*7919,verbose=verbose)]
    else:
        synthetic=real
    def mixture():
        if refresh is None:
            for i in range(sample_draws if generated_fraction else 1):
                part=synthetic[i*len(real):(i+1)*len(real)]
                yield from mixed_head_batches(real,part,generated_fraction,offset=i)
            return
        # Keep one optimizer across successive snapshots. Generation seeds
        # must not overwrite the training RNG when sampling inside fit().
        for chunk,start in enumerate(range(0,steps,refresh)):
            cpu_rng=torch.get_rng_state()
            mps_rng=torch.mps.get_rng_state() if self.device.type=="mps" else None
            cuda_rng=torch.cuda.get_rng_state(self.device) if self.device.type=="cuda" else None
            try:
                snapshot=[]
                for i in range(sample_draws):
                    sampled=sampled_head_batches(self,real,
                        seed=seed+(chunk*sample_draws+i)*7919,verbose=verbose)
                    snapshot.extend(mixed_head_batches(real,sampled,generated_fraction,offset=chunk+i))
            finally:
                torch.set_rng_state(cpu_rng)
                if mps_rng is not None:torch.mps.set_rng_state(mps_rng)
                if cuda_rng is not None:torch.cuda.set_rng_state(cuda_rng,self.device)
            rng=np.random.default_rng(seed+chunk*7919)
            order=iter(rng.permutation(len(snapshot)))
            for offset in range(min(refresh,steps-start)):
                try:index=next(order)
                except StopIteration:
                    order=iter(rng.permutation(len(snapshot)));index=next(order)
                # Step-specific seeds separate dropout from sampling even
                # when the refresh schedule changes.
                torch.manual_seed(seed+2_000_000+start+offset+1)
                yield snapshot[index]
    validation=None
    if validation_batches is not None:
        valreal=_bounded_batches(validation_batches,max_examples)
        valsampled=(sampled_head_batches(self,valreal,seed=seed+100003,verbose=verbose)
                    if generated_fraction else valreal)
        validation=lambda:(b.to(self.device) for b in mixed_head_batches(valreal,valsampled,generated_fraction))
    settings=replace(prior_settings.training,head_steps=int(steps),node_steps=0,
                     learning_rate=learning_rate,seed=seed,feasibility_learning=None,
                     patience=prior_settings.training.patience if validation is not None else None)
    snapshot={k:v.detach().to("cpu").clone() for k,v in self.head.state_dict().items()}
    self.settings=replace(prior_settings,training=settings)
    try:
        return self.fit(lambda:(b.to(self.device) for b in mixture()),
                        validation_batches=validation,verbose=verbose)
    except BaseException:
        self.head.load_state_dict(snapshot)
        raise
    finally:
        self.settings=prior_settings
