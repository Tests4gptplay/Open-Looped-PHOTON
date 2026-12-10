"""Check an interrupted run against a full run without comparing container bytes."""
import argparse
import json
from pathlib import Path

import torch


def exact(a,b):
    if isinstance(a,torch.Tensor):
        return isinstance(b,torch.Tensor) and a.dtype==b.dtype and torch.equal(a,b)
    if type(a)!=type(b):
        return False
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(exact(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        return len(a)==len(b) and all(exact(x,y) for x,y in zip(a,b,strict=True))
    return a==b


def check(full,resumed):
    ck=lambda p:torch.load(p,weights_only=True,map_location='cpu')
    a,b=ck(full),ck(resumed)
    for k in ('step','seed','refinements','data_sha','config','recipe','tokens'):
        assert exact(a[k],b[k]),k
    fields=('model','optimizer','sampling_rng','torch_rng','cuda_rng','held_initial','held_latest','train_trace')
    flags={k:exact(a[k],b[k]) for k in fields}
    assert all(flags.values()),flags
    return dict(step=a['step'],seed=a['seed'],refinements=a['refinements'],exact=flags,
                tensors=len(a['model']),supervised_tokens=a['tokens'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('full',type=Path);p.add_argument('resumed',type=Path)
    a=p.parse_args()
    print(json.dumps(check(a.full,a.resumed),indent=2,allow_nan=False))
