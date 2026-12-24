"""Gradient-informed generic graph edit proposals using a differentiable set map.

The gradient is evaluated on the actual node set of the current graph. It
prioritizes nodes whose features most affect the conditional residual. An
optional screening stage scores a wider candidate neighborhood with a
first-order approximation before expensive full conditional evaluation.
"""
from __future__ import annotations
import numpy as np
import torch
from nodefield.reconstruction.reencoding import RewireMoves, MoveContext, _connected

class ConditionGuidedMoves:
    def __init__(self,encode_nodes,condition_map,target,scale,*,base=None,validity=None,
                 gradient_mix=1.,screen_factor=0,exploration=.25,condition_weight=1.,
                 extra_score=None,additional_loss=None,exact_screen=None):
        self.encode_nodes=encode_nodes;self.condition_map=condition_map
        self.target=torch.as_tensor(target,dtype=torch.float32);self.scale=torch.as_tensor(scale,dtype=torch.float32)
        self.base=base if base is not None else RewireMoves()
        self.validity=validity;self.gradient_mix=float(gradient_mix);self.screen_factor=int(screen_factor)
        self.exploration=float(exploration);self.condition_weight=float(condition_weight)
        self.extra_score=extra_score;self.additional_loss=additional_loss;self.exact_screen=exact_screen;self.screened=0;self.gradient_calls=0;self.generated=0
        self.grad_cache={}
    def __call__(self,a,context):
        key=a.tobytes();cached=self.grad_cache.get(key)
        if cached is None:
            x=np.asarray(self.encode_nodes(np.asarray([a]))[0],np.float32)
            z=torch.as_tensor(x[None]).requires_grad_(True);mask=torch.ones(z.shape[:2],dtype=torch.bool)
            with torch.enable_grad():
                p=self.condition_map(z,mask);loss=((p-self.target)/self.scale).square().mean()
                if self.additional_loss is not None:loss=loss+self.additional_loss(z,mask).mean()
                g=torch.autograd.grad(loss,z)[0].detach().numpy()[0]
            self.gradient_calls+=1;cached=(x,g);self.grad_cache[key]=cached
        x,g=cached
        priority=np.linalg.norm(g,axis=-1);priority/=max(priority.max(),1e-12)
        old=np.asarray(context.node_errors,float);old=old/max(old.max(),1e-12)
        merged=old+self.gradient_mix*priority
        factor=max(1,self.screen_factor)
        wider=MoveContext(merged,context.rng,context.limit*factor,context.edge_probability)
        if factor==1:
            yield from self.base(a,wider);return
        moves=[];matrices=[];seen=set()
        for move in self.base(a,wider):
            self.generated+=1;b=move._apply_known(a);k=b.tobytes()
            if k in seen or not _connected(b) or (self.validity is not None and not self.validity(b)):continue
            seen.add(k);moves.append(move);matrices.append(b)
        if not moves:return
        arr=np.asarray(matrices);nodes=np.asarray(self.encode_nodes(arr));self.screened+=len(nodes)
        # First-order score in the learned condition space. Optional graph
        # priors or latent embedding alignment are caller-owned extra terms.
        score=(self.condition_weight*((nodes-x[None])*g[None]).sum((1,2)) if self.exact_screen is None else np.asarray(self.exact_screen(nodes)))
        if self.extra_score is not None:score+=np.asarray(self.extra_score(arr,nodes))
        random=context.rng.permutation(len(moves));ranked=random[np.argsort(score[random],kind='stable')]
        used=set();r=iter(random.tolist());s=iter(ranked.tolist())
        for k in range(min(context.limit,len(moves))):
            explore=int((k+1)*self.exploration)>int(k*self.exploration)
            stream=r if explore else s
            idx=next((i for i in stream if i not in used),None)
            if idx is None:idx=next((i for i in (s if explore else r) if i not in used),None)
            if idx is None:break
            used.add(idx);yield moves[idx]
