"""Fit reverse node-set condition models without motif tags or graph labels."""
from pathlib import Path
import argparse,json,time
import numpy as np
import torch
from conditional_node_field_graph_generator.node_set_condition import NodeSetConditionEstimator
from conditional_node_field_graph_generator.context_reconstruction import LinearContextEstimator

def data(path):
    d=np.load(path);return torch.tensor(d['x']),torch.tensor(d['mask']).bool(),torch.tensor(d['q']).float()
def metrics(y,p):
    y=y.numpy();p=p.detach().numpy();return dict(mae=np.abs(y-p).mean(0).tolist(),rmse=np.sqrt(((y-p)**2).mean(0)).tolist(),pearson=[float(np.corrcoef(y[:,i],p[:,i])[0,1]) for i in range(y.shape[1])])
def train(args):
    torch.set_num_threads(args.threads);dev=torch.device(args.device);out=args.output or args.data/('node_set_condition_linear_map' if args.context_reconstruction=='linear' else 'node_set_condition');out.mkdir(exist_ok=True,parents=True)
    X,M,Q=data(args.data/'training.npz');V,VM,VQ=data(args.data/f'{args.validation_split}.npz');tests={k:data(args.data/f'{k}.npz') for k in args.test_splits};assert all(not set(map(tuple,Q.tolist()))&set(map(tuple,v[2].tolist())) for v in tests.values())
    result=[]
    if args.context_reconstruction=='linear':
        m=LinearContextEstimator(X.shape[-1],Q.shape[-1]).fit(X,M,Q,alpha=args.ridge_alpha)
        seed=args.seeds[0];torch.save(dict(config=m.config,state=m.state_dict(),context_reconstruction='linear',seed=seed,step=1),out/f'estimator_{seed}.pt')
        result=[dict(seed=seed,step=1,context_reconstruction='linear',validation_split=args.validation_split,dev=metrics(VQ,m(V,VM)),**{k:metrics(q,m(x,mask)) for k,(x,mask,q) in tests.items()})]
        (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(result[0],flush=True);return
    for seed in args.seeds:
        torch.manual_seed(seed);m=NodeSetConditionEstimator(X.shape[-1],Q.shape[-1],width=args.width,layers=args.layers).fit_normalizers(X,M,Q).to(dev);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.001);rng=np.random.default_rng(seed);best=float('inf');t=time.perf_counter()
        for step in range(args.steps):
            ix=rng.integers(len(Q),size=args.batch);x=X[ix].to(dev);mask=M[ix].to(dev);q=Q[ix].to(dev);w=int(mask.sum(1).max());x=x[:,:w];mask=mask[:,:w]
            # Isotropic train-normalized jitter, only on real training sets.
            noise=torch.rand((len(ix),1,1),device=dev)*args.noise;x=x+torch.randn_like(x)*m.x_std*noise*mask[...,None]
            opt.zero_grad(set_to_none=True);loss=(m.normalized_prediction(x,mask)-(q-m.q_mean)/m.q_std).square().mean();loss.backward();opt.step()
            if (step+1)%200==0 or step==args.steps-1:
                m.eval()
                with torch.no_grad():p=torch.cat([m(V[i:i+64].to(dev),VM[i:i+64].to(dev)).cpu() for i in range(0,len(V),64)]);score=float(((p-VQ)/m.q_std.cpu()).square().mean())
                if score<best:best=score;torch.save(dict(config=m.config,state={k:v.detach().cpu() for k,v in m.state_dict().items()},seed=seed,step=step+1,noise=args.noise,context_reconstruction="nonlinear"),out/f'estimator_{seed}.pt')
                print(seed,step+1,round(score,4),round(time.perf_counter()-t,1),flush=True);m.train()
        ck=torch.load(out/f'estimator_{seed}.pt',map_location='cpu',weights_only=True);m.cpu().eval();m.load_state_dict(ck['state']);result.append(dict(seed=seed,step=ck['step'],validation_split=args.validation_split,dev=metrics(VQ,m(V,VM)),**{k:metrics(q,m(x,mask)) for k,(x,mask,q) in tests.items()}))
        print(result[-1],flush=True)
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=Path('.artifacts/artificial_joint_set/wide'));p.add_argument('--output',type=Path);p.add_argument('--context-reconstruction',choices=['linear','nonlinear'],default='nonlinear');p.add_argument('--ridge-alpha',type=float,default=10.);p.add_argument('--seeds',type=int,nargs='+',default=[914,915]);p.add_argument('--steps',type=int,default=2200);p.add_argument('--noise',type=float,default=.3);p.add_argument('--layers',type=int,default=2);p.add_argument('--width',type=int,default=96);p.add_argument('--batch',type=int,default=64);p.add_argument('--threads',type=int,default=2);p.add_argument('--device',default='cpu');p.add_argument('--validation-split',default='dev');p.add_argument('--test-splits',nargs='+',default=['heldout']);train(p.parse_args())
