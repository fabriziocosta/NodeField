"""Append more ZINC training molecules without changing existing held-out groups."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from nodefield.experiments.molecular.run_molecular_nsppk_conditioning import (
    read_json_gz,
    write_json_gz,
    parse_case,
    scaffold_group,
    executor_map,
    DEFAULT_SOURCE,
)


def extend(original,source,dest,workers,seed):
    m=read_json_gz(original);source=Path(source)
    assert hashlib.sha256(source.read_bytes()).hexdigest()==m["source_sha256"]
    hold=set(m["heldout"]);seen=set(m["train"])|hold
    held_groups=set(executor_map(scaffold_group,executor_map(parse_case,m["heldout"],workers),workers))
    values=pd.read_csv(source,usecols=["smiles"]).smiles.dropna().astype(str).tolist()
    rng=np.random.default_rng(seed);order=rng.permutation(len(values));added=[]
    def parse_group(s):
        c=parse_case(s)
        return None if c is None else (c.smiles,scaffold_group(c))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for begin in range(0,len(order),512):
            for result in ex.map(parse_group,[values[i] for i in order[begin:begin+512]]):
                if result is None:continue
                s,g=result
                if s in seen:continue
                seen.add(s)
                if g not in held_groups:added.append(s)
            if begin and begin%8192==0:print(f"Extended cohort scanned {begin:,}, added {len(added):,}",flush=True)
    new={**m,"train":m["train"]+added,"available":len(m["train"])+len(added)+len(m["heldout"]),
         "extension_seed":seed,"original_train_pool":len(m["train"]),"added_training":len(added),
         "extension_protocol":"Append unseen canonical molecules, excluding every original heldout scaffold group; original train prefix and targets unchanged."}
    assert new["train"][:len(m["train"])]==m["train"]
    assert not set(new["train"])&hold
    write_json_gz(dest,new)
    print(f"EXTENDED TRAIN POOL {len(new['train']):,}; original held-out {len(hold):,} and fixed queries unchanged",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original",type=Path,default=Path(".artifacts/molecular_nsppk_conditioning/cohort.json.gz"))
    p.add_argument("--source",type=Path,default=DEFAULT_SOURCE)
    p.add_argument("--destination",type=Path,default=Path(".artifacts/molecular_nsppk_extended/cohort.json.gz"))
    p.add_argument("--workers",type=int,default=8);p.add_argument("--seed",type=int,default=1914)
    a=p.parse_args();extend(a.original,a.source,a.destination,a.workers,a.seed)
