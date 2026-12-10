"""Answer-only supervision versus matched examples with a paired response objective."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

from kv_coarse_fine_index import dataset
from kv_field_rearrangement import DenseProbe, evaluate, stream_audit, view, views
from kv_multikey import SEEDS
from open_looped_photon_kv_repair import AcceptedWrite

ARMS=("iid","triplet_ce","paired")


def examples(n,seed,delay):
    x,q,loc,y,alt,vpos=view(dataset(n,seed,delay,False))
    row=torch.arange(len(y))
    target=x.clone();target[row,loc,vpos]=alt
    otherloc=loc.reshape(-1,2).flip(1).flatten()
    pos=vpos.reshape(-1,2).flip(1).flatten()
    otheralt=alt.reshape(-1,2).flip(1).flatten()
    other=x.clone();other[row,otherloc,pos]=otheralt
    assert torch.all(loc!=otherloc)
    assert torch.all(y!=alt)
    for altered in (target,other):
        assert torch.all((x!=altered).sum((1,2))==1)
    # Indices are consumed by the generator and discarded here. The training
    # function receives only observed records, queries, and answer labels.
    return x,target,other,q,y,alt


def objective(out,y,alt):
    r=torch.arange(len(y))
    a,b,c=out
    base=a[r,y]-a[r,alt]
    cf=b[r,alt]-b[r,y]
    margin=(F.relu(1-base).mean()+F.relu(1-cf).mean())*.5
    la,lc=a.log_softmax(-1),c.log_softmax(-1)
    mixture=torch.logaddexp(la,lc)-0.6931471805599453
    js=(F.kl_div(mixture,la,log_target=True,reduction="batchmean")
        +F.kl_div(mixture,lc,log_target=True,reduction="batchmean"))*.5
    return margin,js


def train(model,examples_,arm,steps,seed):
    opt=torch.optim.AdamW(model.parameters(),lr=.0025)
    rng=torch.Generator().manual_seed(seed+43021)
    trace=[]
    for j in range(steps):
        x,t,o,q,y,alt=examples_[j%len(examples_)]
        i=torch.randint(len(x),(64,),generator=rng)
        if arm=="iid":
            inds=torch.cat((i,torch.randint(len(x),(128,),generator=rng)))
            l,_=model(x[inds],q[inds])
            ce=F.cross_entropy(l,y[inds]);margin=js=ce.new_zeros(())
        else:
            l,_=model(torch.cat((x[i],t[i],o[i]),0),q[i].repeat(3,1))
            ce=F.cross_entropy(l,torch.cat((y[i],alt[i],y[i])))
            if arm=="paired":
                margin,js=objective(l.chunk(3,0),y[i],alt[i])
            else:
                margin=js=ce.new_zeros(())
        loss=ce+.5*margin+.25*js
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (j+1)%200==0:
            trace.append(dict(step=j+1,ce=float(ce.detach()),margin=float(margin.detach()),js=float(js.detach())))
    return trace


def load_base(path):
    c=torch.load(path,map_location="cpu",weights_only=True)
    m=AcceptedWrite(**c["config"]).eval().requires_grad_(False)
    m.load_state_dict(c["state_dict"],strict=True)
    return m,hashlib.sha256(path.read_bytes()).hexdigest()


def main(a):
    torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    m,digest=load_base(a.base)
    em=m.embed.weight.detach()
    if a.load:
        c=torch.load(a.load,weights_only=True)
        assert c["base_sha256"]==digest
        p=DenseProbe(em,"set").eval()
        p.load_state_dict(c["state"],strict=True)
        d=views(48,88271)
        print(json.dumps(dict(metrics=evaluate(p,d["both"],d["familiar"]),stream=stream_audit(m,p,d["both"])),indent=2))
        return
    trainset=[examples(640,5728+t,t) for t in (2,6)]
    d=views(128,43532)
    long_test={k:d[k] for k in ("familiar","both")}
    result=[]
    for arm in ARMS:
        for seed in SEEDS:
            torch.manual_seed(seed)
            reader=DenseProbe(em,"set").eval()
            trace=train(reader,trainset,arm,a.steps,seed)
            score={k:evaluate(reader,v,d["familiar"] if k!="familiar" else None) for k,v in long_test.items()}
            audit=stream_audit(m,reader,d["both"])
            result.append(dict(arm=arm,seed=seed,metrics=score,stream=audit,train=trace))
            print(arm,seed,round(score["both"]["answer"],4),round(score["both"]["target_pair"],4),file=sys.stderr,flush=True)
            if a.save and arm=="paired" and seed==SEEDS[0]:
                torch.save(dict(base_sha256=digest,seed=seed,arm=arm,state=reader.state_dict()),a.save)
                recovered=DenseProbe(em,"set").eval()
                recovered.load_state_dict(torch.load(a.save,weights_only=True)["state"],strict=True)
                assert evaluate(recovered,d["both"],d["familiar"])==score["both"]
    print(json.dumps(dict(base_sha256=digest,steps=a.steps,torch_version=torch.__version__,
                          examples_per_update=192,runs=result),indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("--steps",type=int,default=800)
    p.add_argument("--save",type=Path)
    p.add_argument("--load",type=Path)
    main(p.parse_args())
