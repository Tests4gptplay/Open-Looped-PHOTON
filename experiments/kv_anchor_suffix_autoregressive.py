"""Sequential suffix residual over the large intermediate latent-memory head."""
import argparse, copy, hashlib, json, sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from kv_anchor_suffix_tune import FORMS, SEEDS, qualify, novel, capture, fit as fit_parallel, loss, evaluate
from kv_natural_prefix_address import model
from kv_natural_prefix_optin import open_read
from kv_prefix_anchor_counterfactual import mine

PINS={
 "jane":"13414dee2951c3ee731d76d2ffd822016b2479c892162760c5d0eb2aa5fa7631",
 "moby":"b5e88b71a1cda068e9ab1d94344c9d932338ba6da1a66def97a1aecd9cfcc87d",
 "treasure":"5bc08275eacea8640b1aa185c645283bb8c564d7b23df6b03437d229b4fc6ebd",
 "women":"36831477b339dbcd7e7206119d77e9e58b9727ef3c299d1a1dc4446e1db97850",
}
assert all(len(k)==64 for k in PINS.values())

def datasets(a):
    txt={k:novel(getattr(a,k),v) for k,v in PINS.items()}
    cap=24 if a.smoke else 256
    test=8 if a.smoke else 64
    tr=[]
    for j,k in enumerate(("jane","moby")):
        for i,form in enumerate(FORMS):
            tr+=qualify(mine(txt[k],form,cap,972213+113*j+19*i,2 if i!=1 else 3))
    tr=list({tuple(r["good"]):r for r in tr}.values())
    assert len(tr)>=(40 if a.smoke else 1000),len(tr)
    ev={}
    for j,k in enumerate(("treasure","women")):
        for i,form in enumerate(FORMS):
            rs=qualify(mine(txt[k],form,test,972377+113*j+19*i,2 if i!=1 else 3,
                            history_exclude=txt["jane"]+"\n"+txt["moby"]))
            assert len(rs)>=(4 if a.smoke else 24),(k,i,len(rs))
            ev[f"{k}/{i}"]=rs
    assert not {x for z in tr for x in z["good"]}&{x for rs in ev.values() for z in rs for x in z["good"]}
    return tr,ev

class Auto(nn.Module):
    def __init__(self,initial,dim,size=96):
        super().__init__()
        self.old=copy.deepcopy(initial).requires_grad_(False)
        self.context=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,size),nn.GELU(),nn.Linear(size,size))
        self.init=nn.Linear(size,size)
        self.emb=nn.Embedding(28,32) # internal token 27 is BOS, never an output class
        self.cell=nn.GRUCell(32+size,size)
        self.delta=nn.Linear(size,27)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def sequence(self,q,kv,gold=None,teacher=None):
        fixed=self.old(q,kv)
        span=self.context(torch.cat((q,kv),1))
        st=self.init(span).tanh()
        last=torch.full((len(q),),27,dtype=torch.long,device=q.device)
        out=[]
        for j in range(7):
            st=self.cell(torch.cat((self.emb(last),span),1),st)
            z=fixed[:,j]+self.delta(st)
            out.append(z)
            last=z.argmax(1)
            if gold is not None and teacher is not None:
                last=torch.where(teacher[:,j]&(gold[:,j]>=0),gold[:,j],last)
        return torch.stack(out,1)

    def forward(self,q,kv):
        return self.sequence(q,kv)

def fit_auto(head,data,seed,steps):
    q,k,y=data
    rng=torch.Generator().manual_seed(seed+765091)
    opt=torch.optim.AdamW([p for p in head.parameters() if p.requires_grad],lr=.0015)
    trace=[]
    for j in range(steps):
        i=(2*torch.randint(len(y)//2,(32,),generator=rng)[:,None]+torch.arange(2)).flatten()
        opposite=i^1
        z=y[i]
        schedule=.85-.35*j/max(1,steps-1)
        tf=torch.rand(z.shape,generator=rng)<schedule
        a=head.sequence(q[i],k[i],z,tf)
        always=torch.ones_like(tf)
        v=head.sequence(q[i],k[i],z,always)
        foil=head.sequence(q[opposite],k[opposite],z,always)
        wd=head.sequence(q[i],torch.zeros_like(k[i]),z,always)
        right=loss(v,z)
        end=(z==26).long().argmax(1)
        eos=F.cross_entropy(a[torch.arange(len(z)),end],torch.full_like(end,26))
        total=.65*loss(a,z).mean()+.35*right.mean()+.32*F.relu(.40+right-loss(foil,z)).mean()+ \
              .15*F.relu(.20+right-loss(wd,z)).mean()+.12*eos
        assert torch.isfinite(total)
        opt.zero_grad(set_to_none=True);total.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(),3.,error_if_nonfinite=True);opt.step()
        if (j+1)%100==0 or j+1==steps:trace.append([j+1,float(total.detach()),float(eos.detach())])
    return trace

def main(a):
    torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    tr,held=datasets(a)
    if a.counts:
        print(json.dumps(dict(extra=len(tr),held={k:len(v) for k,v in held.items()})));return
    a.out.mkdir(parents=True,exist_ok=True)
    m=model(a)
    assert hashlib.sha256(a.head.read_bytes()).hexdigest()=="22daa665b31f623f8471f7702e00be38418d233fe32d098a532bc7e1cbca9700"
    old,info=open_read(a.head)
    if a.capture:
        old_fit=torch.load(a.old_cache,map_location="cpu",weights_only=True)
        f=capture(m,tr)
        all_=tuple(torch.cat((x,y)) for x,y in zip(old_fit["features"],f,strict=True))
        torch.save(dict(features=all_,old_fit_hash=old_fit["fit_hash"],
                       extra_hash=hashlib.sha256(repr(tr).encode()).hexdigest()),a.out/"learn.pt")
        return
    if a.baseline:
        print(json.dumps(dict(panels=evaluate(m,old,held)),separators=(",",":")));return
    f=torch.load(a.out/"learn.pt",map_location="cpu",weights_only=True)
    assert f["extra_hash"]==hashlib.sha256(repr(tr).encode()).hexdigest()
    z=f["features"]
    seed=a.seed
    torch.manual_seed(seed)
    head=copy.deepcopy(old).eval().requires_grad_(True) if a.parallel else Auto(old,info["dim"]).eval()
    trace=(fit_parallel if a.parallel else fit_auto)(head,z,seed,2 if a.smoke else 600)
    panels=evaluate(m,head,held)
    variant="parallel" if a.parallel else "autoregressive"
    print(json.dumps(dict(seed=seed,variant=variant,trace=trace,panels=panels,params=sum(p.numel() for p in head.parameters()),
       trainable=sum(p.numel() for p in head.parameters() if p.requires_grad),fit_pairs=len(z[0])//2,
       old_fit_hash=f["old_fit_hash"],extra_hash=f["extra_hash"]),separators=(",",":")))
    if not a.smoke:
        torch.save(dict(format="anchor-seq-v1" if not a.parallel else "cue-natural-v1",state_dict=head.state_dict(),
                   dim=info["dim"],seed=seed,alpha=.009,threshold=0.,support=0.),a.out/f"{variant}-{seed}.pt")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("jane","moby","treasure","women","base","head","old_cache","out"):p.add_argument(k,type=Path)
    for k in ("counts","capture","smoke","baseline","parallel"):p.add_argument("--"+k,action="store_true")
    p.add_argument("--seed",type=int,choices=SEEDS,default=1501)
    main(p.parse_args())
