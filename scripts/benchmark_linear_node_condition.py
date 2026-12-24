"""Fit/evaluate train-only linear additive set-to-condition map as baseline."""
import argparse,json
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def data(root,split):
 d=np.load(root/f'{split}.npz');m=d['mask'];return np.concatenate([(d['x']*m[...,None]).sum(1),m.sum(1,keepdims=True)],axis=1),d['q']
def metrics(y,p):
 return dict(mae=np.abs(y-p).mean(0).tolist(),pearson=[float(np.corrcoef(y[:,i],p[:,i])[0,1]) for i in range(y.shape[1])],all_rounded_exact=float(np.mean(np.all(np.rint(p)==y,axis=1))))
def run(args):
 X,Q=data(args.data,'training');V,VQ=data(args.data,args.validation_split);scale=StandardScaler().fit(X);Xs=scale.transform(X);std=Q.std(0).clip(1e-6);trials=[]
 for a in [.001,.01,.1,1.,10.,100.]:
  model=Ridge(alpha=a).fit(Xs,Q);p=model.predict(scale.transform(V));trials.append((float(np.mean(((p-VQ)/std)**2)),a,model))
 score,a,m=min(trials,key=lambda r:r[0]);report=dict(alpha=a,validation_split=args.validation_split,validation_normalized_mse=score,validation=metrics(VQ,m.predict(scale.transform(V))))
 for split in args.test_splits:
  x,q=data(args.data,split);assert not set(map(tuple,Q.tolist()))&set(map(tuple,q.tolist()));report[split]=metrics(q,m.predict(scale.transform(x)))
 args.output.mkdir(parents=True,exist_ok=True);(args.output/'summary.json').write_text(json.dumps(report,indent=2)+'\n');np.savez(args.output/'linear_weights.npz',weight=m.coef_/scale.scale_[None,:],bias=m.intercept_-(m.coef_/scale.scale_[None,:])@scale.mean_,q_std=std)
 print(report,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--validation-split',default='dev');p.add_argument('--test-splits',nargs='+',default=['heldout']);run(p.parse_args())
