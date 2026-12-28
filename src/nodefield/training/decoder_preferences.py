"""Learn graph preferences from independently measured counterfactuals.

The frozen field supplies the same node set for both sides of each preference.
A domain may provide an error callback; no learned condition readout is treated
as an independent verifier. The typed decoder and feasibility guard are shared.
"""
from dataclasses import dataclass, replace
from copy import deepcopy
from numbers import Integral
import math

import numpy as np
import torch
from torch.nn import functional as F

from nodefield.contracts import NodeProposal
from nodefield.generation.feasibility_repair import FeasibilityRepair
from nodefield.reconstruction.typed_graph_head import typed_loss
from nodefield.training.head_adaptation import (
    _bounded_batches, mixed_head_batches, sampled_head_batches,
)
from nodefield.training.early_stopping import EarlyStopping


@dataclass(frozen=True)
class DecoderPreferenceSettings:
    steps: int = 200
    max_examples: int = 1024
    validation_examples: int = 64
    radii: tuple = (.05, .15, .3)
    gradient_ratio: float = .3
    temperature: float = .1
    trust_weight: float = 1.
    learning_rate: float = 2e-4
    guard_feasibility: bool = True
    context_directions: bool = True

    def __post_init__(self):
        for name in ("steps", "max_examples", "validation_examples"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not self.radii or any(not math.isfinite(r) or r <= 0 for r in self.radii):
            raise ValueError("Preference radii must be positive and finite")
        for name in ("guard_feasibility", "context_directions"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be Boolean")
        if not math.isfinite(self.trust_weight) or self.trust_weight < 0:
            raise ValueError("trust_weight must be finite and nonnegative")
        for name in ("gradient_ratio", "temperature", "learning_rate"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")


def _direct_error(adapter, conditions, graphs):
    q = np.asarray(conditions)
    actual = adapter.descriptor(graphs)
    return np.linalg.norm(actual-q, axis=1)/np.maximum(np.linalg.norm(q, axis=1), 1e-8)


def _verifier(model, condition_error):
    if condition_error is not None:
        if not callable(condition_error):
            raise TypeError("condition_error must be a callable")
        return condition_error
    adapter = getattr(model, "domain_adapter", None)
    if getattr(getattr(adapter, "condition_provider", None), "observed", False):
        return lambda q, graphs: _direct_error(adapter, q, graphs)
    return None


def _raw(model, batch):
    if batch.raw_condition is not None:
        return batch.raw_condition.numpy()
    scale = model.condition_scale
    if torch.is_tensor(scale):
        scale = scale.detach().cpu().numpy()
    return batch.q.numpy() * (1. if scale is None else np.asarray(scale))


def _unit_rms(shift, mask):
    shift = shift * mask[..., None]
    rms = (shift.square().sum((1, 2)) /
           (mask.sum(1)*shift.shape[-1]).clamp_min(1)).sqrt()
    return shift / rms[:, None, None].clamp_min(1e-10)


def _head_input(model, nodes):
    return nodes if model.head_transform is None else model.head_transform(nodes)


@torch.no_grad()
def _packets(model, batch, nodes, raw, plan):
    a, d, p = model.head.predict(_head_input(model, nodes), batch.q, batch.mask)
    z, a, d, p = (v.detach().cpu().numpy() for v in (nodes, a, d, p))
    n = batch.node_counts.cpu().numpy()
    e = batch.edge_counts.cpu().numpy().astype(int)
    counts = batch.inventory.cpu().numpy().astype(int)
    return [NodeProposal(z[i, :k], a[i, :k], d[i, :k], p[i, :k, :k],
                         int(k), int(e[i]), raw[i], counts[i],
                         None if plan.edge_inventory is None else plan.edge_inventory[i])
            for i, k in enumerate(n)]


def _measure(model, candidates, raw, error, *, guard_feasibility=True):
    distances = np.full(len(candidates), np.inf)
    violations = np.full(len(candidates), np.inf)
    indices = [i for i, c in enumerate(candidates) if c is not None]
    if indices:
        graphs = [candidates[i].graph for i in indices]
        values = np.asarray(error(raw[np.asarray(indices) % len(raw)], graphs), dtype=float)
        if values.shape != (len(graphs),) or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("condition_error must return one finite nonnegative error per graph")
        distances[indices] = values
        estimator = model.feasibility_estimator if guard_feasibility else None
        counts = (np.zeros(len(graphs)) if estimator is None else
                  np.asarray(estimator.number_of_violations(graphs), dtype=float))
        if counts.shape != (len(graphs),) or not np.isfinite(counts).all() or (counts < 0).any():
            raise ValueError("Invalid feasibility violation counts")
        violations[indices] = counts
    return distances.reshape(-1, len(raw)), violations.reshape(-1, len(raw))


def _targets(model, real, original, candidates):
    labels = original.labels.clone()
    adjacency = original.adjacency.clone()
    adapter = getattr(model, "domain_adapter", None)
    node_map = getattr(adapter, "node_map", None)
    edge_map = getattr(adapter, "edge_map", None)
    if node_map is None:
        symbols = getattr(model.decoder, "node_labels", None)
        node_map = {v:i for i,v in enumerate(range(model.head.n_labels) if symbols is None else symbols)}
    if edge_map is None:
        symbols = getattr(model.decoder, "edge_labels", None)
        edge_map = {v:i+1 for i,v in enumerate(range(model.head.n_edge_types) if symbols is None else symbols)}
    for i, candidate in enumerate(candidates):
        if candidate is None:
            continue
        graph = candidate.graph
        k = int(real.node_counts[i])
        if set(graph) != set(range(k)):
            raise ValueError("Preferences require decoded node IDs matching proposal slots")
        adjacency[i].zero_()
        for u, data in graph.nodes(data=True):
            labels[i, u] = node_map[data["label"]]
        for u, v, data in graph.edges(data=True):
            adjacency[i, u, v] = adjacency[i, v, u] = edge_map[data["label"]]
    return replace(original, labels=labels, adjacency=adjacency)


def _plan(model, raw, batch):
    planner = getattr(model.planner, "training_plan", None)
    if planner is None:
        return model.planner(raw)
    return planner(raw, batch.node_counts.numpy(), batch.edge_counts.numpy().astype(int))


def _collect(model, real, aligned, error, config, seed, verbose):
    from tqdm.auto import tqdm
    rng = torch.Generator(device="cpu").manual_seed(seed)
    rows = []
    with FeasibilityRepair.resolve(model, 0, None, seed, refinement_budget=0) as decoder:
        for r, s in tqdm(zip(real, aligned), total=len(real), desc="Decode / score experimental alternatives",
                         unit="batch", disable=not verbose):
            raw = _raw(model, r)
            b = s.to(model.device)
            z, mask = b.nodes, b.mask
            plan = _plan(model, raw, r)
            # Eight candidate perturbations at default radii. Use both signs
            # of the learned correction and independent random directions.
            states = [z]
            if config.context_directions and model.context is not None and model.context.mode != "sum" and b.reverse_target is not None:
                with torch.enable_grad():
                    x = z.detach().requires_grad_(True)
                    pred = model.context.predict(x, mask, target_dim=b.reverse_target.shape[-1])
                    target = b.reverse_target
                    loss = ((pred-target).square().sum(-1) /
                            target.square().sum(-1).clamp_min(1e-8)).mean()
                    direction = _unit_rms(-torch.autograd.grad(loss, x)[0].detach(), mask)
                states.extend(z + r0*direction for r0 in config.radii)
                states.append(z - config.radii[len(config.radii)//2]*direction)
            else:
                for radius in (*config.radii, config.radii[len(config.radii)//2]):
                    direction = _unit_rms(torch.randn(z.shape, generator=rng).to(z), mask)
                    states.append(z + radius*direction)
            for radius in config.radii:
                direction = _unit_rms(torch.randn(z.shape, generator=rng).to(z), mask)
                states.append(z + radius*direction)
            states.append(z + config.radii[len(config.radii)//2] *
                          _unit_rms(torch.randn(z.shape, generator=rng).to(z), mask))
            candidates = decoder.decode_many([p for state in states
                                              for p in _packets(model, b, state, raw, plan)])
            distances, violations = _measure(model, candidates, raw, error, guard_feasibility=config.guard_feasibility)
            count = len(raw)
            eligible = np.isfinite(distances) & (violations <= violations[0])
            best = np.where(eligible, distances, np.inf).argmin(axis=0)
            origins = candidates[:count]
            chosen = [candidates[j*count+i] for i, j in enumerate(best)]
            gain = np.zeros(count, dtype=np.float32)
            for i, j in enumerate(best):
                if np.isfinite(distances[0,i]) and distances[j,i] < distances[0,i]-1e-8:
                    gain[i] = distances[0,i]-distances[j,i]
                else:
                    chosen[i] = origins[i]
            rows.append((r, s, _targets(model,r,s,origins), _targets(model,r,s,chosen), gain))
    return rows


def graph_preference_scores(outputs, mask, labels, adjacency):
    atom, degree, edge, types, u, v = outputs[:6]
    valid = mask[:,u] & mask[:,v]
    target = adjacency[:,u,v]
    bonded = valid & (target > 0)
    node_log = F.log_softmax(atom,-1).gather(-1,torch.where(mask,labels,0)[...,None]).squeeze(-1)
    count = (adjacency>0).sum(-1).clamp(max=degree.shape[-1]-1)
    degree_log = F.log_softmax(degree,-1).gather(-1,count[...,None]).squeeze(-1)
    edge_log = torch.where(target>0,F.logsigmoid(edge),F.logsigmoid(-edge))
    type_log = F.log_softmax(types,-1).gather(-1,torch.where(bonded,target-1,0).long()[...,None]).squeeze(-1)
    return ((node_log*mask).sum(1)+.25*(degree_log*mask).sum(1)+
            (edge_log*valid).sum(1)+(type_log*bonded).sum(1))/mask.sum(1).clamp_min(1)


def _head_trust(student, teacher, mask):
    a,d,e,t,u,v = student[:6]
    ra,rd,re,rt = teacher[:4]
    active = mask[:,u]&mask[:,v]
    def categorical(new,old):
        logp,logq = F.log_softmax(new,-1),F.log_softmax(old,-1)
        return (logq.exp()*(logq-logp)).sum(-1)
    def mean(x,m):
        return (x*m).sum()/m.sum().clamp_min(1)
    edge_kl = (F.binary_cross_entropy_with_logits(e,re.sigmoid(),reduction="none") -
               F.binary_cross_entropy_with_logits(re,re.sigmoid(),reduction="none"))
    return (mean(categorical(a,ra),mask)+mean(categorical(d,rd),mask)+
            mean(edge_kl,active)+mean(categorical(t,rt),active))


def _balanced_weight(base, auxiliary, params, ratio):
    def norm(loss):
        gs = torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
        return torch.stack([g.detach().float().square().sum() for g in gs if g is not None]).sum().sqrt()
    return float((ratio*norm(base)/norm(auxiliary).clamp_min(1e-12)).clamp(max=10.))


@torch.no_grad()
def _validate(model, real, aligned, error, seed, *, guard_feasibility=True):
    distances, violations = [], []
    model.head.eval()
    with FeasibilityRepair.resolve(model,0,None,seed,refinement_budget=0) as decoder:
        for r, s in zip(real,aligned):
            raw = _raw(model,r)
            b = s.to(model.device)
            candidates = decoder.decode_many(_packets(model,b,b.nodes,raw,_plan(model,raw,r)))
            d,v = _measure(model,candidates,raw,error,guard_feasibility=guard_feasibility)
            distances.extend(d[0])
            violations.extend(v[0])
    d,v = np.asarray(distances),np.asarray(violations)
    valid = np.isfinite(d)
    return d,v,valid


def fit_decoder_preferences(self, batches, *, settings=None, condition_error=None,
                            validation_batches=None, seed=None, verbose=0):
    """Train preferences on verified graphs, never on the learned proxy alone.

    condition_error(q, graphs) returns nonnegative independently measured errors
    for paired rows; observed condition providers automatically use relative L2.
    A feasibility estimator, if fitted, guards against increasing violations.
    Validation compares actual decoded graphs on fixed independent node draws.
    """
    from tqdm.auto import tqdm
    cfg = settings if settings is not None else DecoderPreferenceSettings()
    error = _verifier(self, condition_error)
    if error is None:
        raise ValueError("Verified preferences require an observed condition or condition_error callback")
    seed = self.settings.training.seed + 6832 if seed is None else int(seed)
    original_state = deepcopy(self.head.state_dict())
    flags = [p.requires_grad for p in self.head.parameters()]
    self.backbone.eval()
    self.head.eval().requires_grad_(True)
    try:
        real = _bounded_batches(batches,cfg.max_examples)
        aligned = sampled_head_batches(self,real,seed=seed,verbose=verbose)
        rows = _collect(self,real,aligned,error,cfg,seed,verbose)
        gains = np.concatenate([row[-1] for row in rows])
        if not (gains>0).any():
            return [dict(stage="decoder_preference",step=0,verified_pairs=0, skipped=True)]
        mean = gains[gains>0].mean()
        if verbose:
            tqdm.write(f"Verified {int((gains>0).sum())}/{len(gains)} training preferences "
                       f"with mean error improvement {mean:.4g}")
        reference = []
        for _,s,_,_,_ in rows:
            b = s.to(self.device)
            with torch.no_grad():
                reference.append(tuple(x.detach().cpu() for x in self.head.forward_upper(
                    _head_input(self,b.nodes),b.q,b.mask)))
        validation = None
        if validation_batches is not None:
            val = _bounded_batches(validation_batches,cfg.validation_examples)
            valign = sampled_head_batches(self,val,seed=seed+100003,verbose=verbose)
            baseline = _validate(self,val,valign,error,seed,guard_feasibility=cfg.guard_feasibility)
            validation = (val,valign,baseline)
        stopper = EarlyStopping(self.settings.training.patience,self.settings.training.min_delta)
        def metric(measured):
            d,v,valid = measured
            if validation is None:
                return float(d[valid].mean())
            base_d,base_v,base_valid = validation[2]
            # Fixed penalty for failing to decode, plus an independent
            # non-regression guard for learned structural support.
            penalty = 1. + float(base_d[base_valid].max(initial=0.))
            risk = float(np.where(np.isfinite(v),v,1e6).mean())
            base_risk = float(np.where(np.isfinite(base_v),base_v,1e6).mean())
            return float(np.where(valid,d,penalty).mean()) + max(0.,risk-base_risk)
        if validation is not None:
            stopper.observe(self.head,metric(validation[2]),0)
        params = tuple(self.head.parameters())
        optimizer = torch.optim.AdamW(params,lr=cfg.learning_rate)
        rng = np.random.default_rng(seed)
        order = iter(rng.permutation(len(rows)))
        epoch = 0
        history = []
        scale = None
        progress = tqdm(range(1,cfg.steps+1),desc="Learn verified graph preferences",
                        unit="step",disable=not verbose)
        for step in progress:
            try:
                i = next(order)
            except StopIteration:
                order = iter(rng.permutation(len(rows)))
                i = next(order)
                epoch += 1
            r,s,original,selected,gain = rows[i]
            mix = next(mixed_head_batches([r],[s],.5,offset=epoch+i)).to(self.device)
            b, selected = original.to(self.device),selected.to(self.device)
            torch.manual_seed(seed+step)
            optimizer.zero_grad(set_to_none=True)
            self.head.train()
            imitation = typed_loss(self.head,_head_input(self,mix.nodes),mix.q,mix.mask,mix.labels,mix.adjacency)
            self.head.eval()
            current = self.head.forward_upper(_head_input(self,b.nodes),b.q,b.mask)
            ref = tuple(x.to(self.device) for x in reference[i])
            trust = _head_trust(current,ref,b.mask)
            base = imitation+cfg.trust_weight*trust
            def delta(outputs):
                return (graph_preference_scores(outputs,b.mask,selected.labels,selected.adjacency)-
                        graph_preference_scores(outputs,b.mask,b.labels,b.adjacency))
            weight = torch.as_tensor(np.clip(gain/mean,0.,3.),device=self.device)
            preference = (F.softplus(-(delta(current)-delta(ref))/cfg.temperature)*weight).sum()/weight.sum().clamp_min(1)
            if (gain>0).any() and (scale is None or step%20==0):
                c = _balanced_weight(base,preference,params,cfg.gradient_ratio)
                scale = c if scale is None else .75*scale+.25*c
            loss = base+(scale or 0.)*preference
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,self.settings.training.gradient_clip)
            optimizer.step()
            row = dict(stage="decoder_preference",step=step,loss=float(loss.detach()),
                       preference_loss=float(preference.detach()),trust_loss=float(trust.detach()),
                       verified_pairs=int((gains>0).sum()), mean_verified_gain=float(mean))
            history.append(row)
            if validation is not None and (step%self.settings.training.validation_interval==0 or step==cfg.steps):
                measured = _validate(self,*validation[:2],error,seed,guard_feasibility=cfg.guard_feasibility)
                score = metric(measured)
                stopped = stopper.observe(self.head,score,step)
                row.update(validation_loss=score,best_step=stopper.best_step,
                           preference_validation_decoded=int(measured[2].sum()),
                           preference_validation_requests=len(measured[2]))
                if verbose:
                    progress.set_postfix(loss=f"{row['loss']:.4g}",val=f"{score:.4g}",
                                         best=stopper.best_step)
                if stopped:
                    break
        if validation is not None and self.settings.training.restore_best:
            stopper.restore(self.head)
            history[-1].update(best_step=stopper.best_step,restored_best=True)
        return history
    except BaseException:
        self.head.load_state_dict(original_state)
        raise
    finally:
        self.head.eval()
        for p,flag in zip(self.head.parameters(),flags):
            p.requires_grad_(flag)


def fit_decoder(self, batches, *, steps=400, generated_fraction=.5,
                max_examples=2048, sample_refresh_interval=100,
                preference_settings=DecoderPreferenceSettings(), condition_error=None,
                validation_batches=None, seed=None, verbose=0):
    """Default post-field decoder refinement: refresh, then verified preferences.

    Pass steps=0 to disable adaptation independently, or preference_settings=None to disable preferences. For opaque
    conditions without an independent oracle, only the refresh stage runs.
    """
    if isinstance(steps, bool) or not isinstance(steps, Integral) or steps < 0:
        raise ValueError("Decoder adaptation steps must be a nonnegative integer")
    history = self.fit_head_on_samples(batches,steps=steps,generated_fraction=generated_fraction,
        max_examples=max_examples,sample_refresh_interval=sample_refresh_interval,
        seed=seed,validation_batches=validation_batches,verbose=verbose) if steps else []
    history = [{**row,"stage":"mixed_head"} for row in history]
    if preference_settings is not None:
        if _verifier(self,condition_error) is not None:
            history.extend(self.fit_decoder_preferences(batches,settings=preference_settings,
                condition_error=condition_error,validation_batches=validation_batches,seed=seed,verbose=verbose))
        else:
            history.append(dict(stage="decoder_preference",step=0,skipped=True,
                                reason="No independent condition error"))
            if verbose:
                print("Skip graph preferences: no independent condition error")
    return history
