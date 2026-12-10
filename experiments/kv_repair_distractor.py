"""Address-control test: both values are present and source/distractor order is randomized."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from open_looped_photon_kv_repair import (AcceptedWrite, Reader, VOCAB, capture, example,
                                         measure, pair_flip, training)


def mixed(n,lag,seed,independent=False):
    x,y,ix=example(n,lag,seed)
    g=torch.Generator().manual_seed(seed+521)
    other=((ix[:n]-2+torch.randint(1,3,(n,),generator=g))%3+2).repeat(2)*4
    row=torch.arange(2*n)
    x[row,other]=VOCAB.index(";")
    if independent:
        ids=torch.tensor([VOCAB.index(c) for c in "az"])
        x[row,other+3]=ids[torch.randint(2,(n,),generator=g)].repeat(2)
    else:
        x[row,other+3]=pair_flip(y)
    assert torch.equal(x[:, -4:],pair_flip(x[:,-4:]))
    assert (x!=pair_flip(x)).sum(-1).eq(1 if independent else 2).all()
    return x,y,ix


def main(a):
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    z=torch.load(a.base,weights_only=True,map_location="cpu")
    model=AcceptedWrite(**z["config"]).eval().requires_grad_(False)
    model.load_state_dict(z["state_dict"],strict=True)
    model.write=not a.native
    model.tail_scale=2. if a.direct_value and model.write else 0.
    ids=[VOCAB.index(c) for c in "az"]
    train=[capture(model,mixed(384,l,2400+l,a.independent)) for l in (1,4)]
    tests={str(l):capture(model,mixed(128,l,7100+l,a.independent),True) for l in (1,4,16,32)}
    rows=[]
    for seed in (9011,9021,9031):
        torch.manual_seed(seed)
        reader=Reader(model.core.d2,model.core.d0,len(VOCAB)).eval()
        training(reader,train,seed,a.steps)
        result={l:measure(model,reader,test,state,ids) for l,(test,state) in tests.items()}
        if a.save and seed==9011:
            info=dict(reader=reader.state_dict(),write=model.write,tail_scale=model.tail_scale,seed=seed,config=z["config"],
                      base_sha256=hashlib.sha256(a.base.read_bytes()).hexdigest())
            torch.save(info,a.save)
            w=torch.load(a.save,weights_only=True,map_location="cpu")
            restored=Reader(model.core.d2,model.core.d0,len(VOCAB)).eval()
            restored.load_state_dict(w["reader"],strict=True)
            assert measure(model,restored,*tests["1"],ids)==result["1"]
        rows.append(dict(seed=seed,metrics=result))
        print(seed,[round(v["full"]["accuracy"],3) for v in result.values()],file=__import__("sys").stderr,flush=True)
    print(json.dumps(dict(base_sha256=hashlib.sha256(a.base.read_bytes()).hexdigest(),
                          trained_on="independent matched-pair distractor" if a.independent else "every case has opposite distractor",direct_value=a.direct_value,native=a.native,steps=a.steps,runs=rows,
                          checkpoint_sha256=hashlib.sha256(a.save.read_bytes()).hexdigest() if a.save else None),
                     indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("--steps",type=int,default=600)
    p.add_argument("--save",type=Path)
    p.add_argument("--direct-value",action="store_true")
    p.add_argument("--native",action="store_true")
    p.add_argument("--independent",action="store_true")
    main(p.parse_args())
