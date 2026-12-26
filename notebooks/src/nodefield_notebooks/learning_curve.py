"""Matched data, neural capacity, and training-effort curves."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .abstract_anchor_study import summary


def arm_table(arms):
    """Collect completed, explicitly named arms; never substitute a missing run."""
    rows=[]
    for name,arm in arms.items():
        arm=Path(arm)
        if not (arm/'metrics.json').exists():continue
        frame=summary(arm.parent)
        item=frame.loc[frame.variant==arm.name].iloc[0].to_dict()
        config=json.loads((arm/'config.json').read_text())
        item.update(experiment=name,arm=str(arm),width=config['width'],layers=config['layers'],
                    neural_seconds=item['anchor_seconds']+item['flow_seconds']+item['adapt_seconds'],
                    flow_batch_passes=item['flow_updates']*config['batch_size']/item['train_count'],
                    point_batch_passes=item['anchor_updates']*config['batch_size']/item['train_count'])
        rows.append(item)
    return pd.DataFrame(rows)


def power_slope(arms, metric, *, replicates=2500, seed=837):
    """Descriptive no-floor log-log slope with paired query bootstrap.

    The data size sweep must have identical references, architecture, update
    schedule, and metric units. The bootstrap measures query uncertainty, not
    seed or hyperparameter variation; no extrapolation is justified.
    """
    inputs=[]
    for size,path in sorted(arms.items()):
        p=Path(path)/'test_draws.csv'
        if not p.exists():continue
        t=pd.read_csv(p).groupby('query')[metric].mean()
        if metric=='valid':t=1-t
        inputs.append((int(size),t))
    if len(inputs)<3:return None
    data=pd.concat([t.rename(n) for n,t in inputs],axis=1,join='inner').dropna()
    if data.empty or (data.mean(0)<=0).any():return None
    x=np.log(np.asarray(data.columns,dtype=float));x-=x.mean()
    def slope(means):return -np.sum(x*np.log(np.maximum(means,1e-9)),axis=-1)/np.sum(x*x)
    y=data.to_numpy()
    point=float(slope(y.mean(0)))
    rng=np.random.default_rng(seed)
    index=rng.integers(len(y),size=(replicates,len(y)))
    boot=slope(y[index].mean(1))
    lower,upper=np.quantile(boot,[.025,.975])
    return dict(metric='invalid_rate' if metric=='valid' else metric,alpha=point,
                lower=float(lower),upper=float(upper),sizes=list(map(int,data.columns)),queries=len(data),
                model='error ~ N^(-alpha), no fitted floor')


def learning_history(arms, filename, *, stage='node'):
    records=[]
    for name,arm in arms.items():
        p=Path(arm)/filename
        if not p.exists():continue
        data=pd.read_csv(p)
        data=data[data.stage==stage].copy()
        data['experiment']=name
        records.append(data)
    return pd.concat(records,ignore_index=True) if records else pd.DataFrame()
