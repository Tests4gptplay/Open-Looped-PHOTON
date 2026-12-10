"""Opt-in residual over committed native KV; matched book experiment."""
import argparse
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from statistics import median
import time

import torch
from torch import nn
from torch.nn import functional as F

from kv_multikey import SEEDS
from looped_photon_v07_char_lm import VOCAB, corpus as alice, windows, encode
from looped_photon_v07_model import slots
from looped_photon_v08_boundary_bridge import BoundaryBridge
from looped_photon_v08_oz_replication import oz

ARMS=("local","dense","top2","shifted")
TRAIN_N=1024
TEST_N={24:128,64:256,112:128}
N_Y=4


def flatten(t):
    return t.transpose(1,2).flatten(2)


class Readout(nn.Module):
    def __init__(self,hidden,width):
        super().__init__()
        self.width=width
        self.q=nn.Linear(hidden,16)
        self.k=nn.Linear(width,16)
        self.v=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,16))
        self.out=nn.Sequential(nn.Linear(hidden+16,32),nn.GELU(),nn.Linear(32,len(VOCAB)))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self,h,k,v,b,mode,indices=False):
        q=self.q(h)
        if mode=="local":
            a=F.pad(h,(0,self.width-h.shape[-1])) if self.width>=h.shape[-1] else h[...,:self.width]
            u=self.v(a)
            picked=None
        else:
            score=(self.k(k)*q[:,None]).sum(-1)*.25
            picked=None
            if mode in ("top2","shifted"):
                score,picked=score.topk(2,dim=1)
                src=v if mode=="top2" else v.roll(1,1)
                v=src.gather(1,picked[:,:,None].expand(-1,-1,v.shape[-1]))
            u=(score.softmax(1)[:,:,None]*self.v(v)).sum(1)
        result=b+self.out(torch.cat((h,u),1))
        return (result,picked) if indices else result


class StreamingReadout(BoundaryBridge):
    """Opt-in read at prediction time. Native accepted-write transaction is inherited."""
    def __init__(self, **config):
        super().__init__(**config)
        self.reader=None
        self.mode="native"

    def prefill(self,prompt):
        # Use the same path for initial tokens and generated tokens.
        s=super().prefill(prompt[:,:0])
        for t in prompt.split(1,dim=1) if prompt.size(1) else ():
            s=self.accept(s,self.predict(s),t)
        return s

    def features(self,s,decision):
        return (decision.token_hidden[:,0],flatten(s.kv.k)[:,:-2],
                flatten(s.kv.v)[:,:-2],decision.logits[:,0])

    def predict(self,s,depth=None):
        d=super().predict(s,depth)
        if self.reader is None or self.mode=="native" or slots(s)<4:
            return d
        return replace(d,logits=self.reader(*self.features(s,d),self.mode)[:,None])


@torch.no_grad()
def capture(m,text,ctx,bsize=64):
    m.mode="native"
    out=[]
    for seq in text.split(bsize):
        s=m.prefill(seq[:,:ctx])
        parts=[]
        for j in range(ctx,seq.size(1)):
            d=m.predict(s)
            parts.append(m.features(s,d)+(seq[:,j],))
            s=m.accept(s,d,seq[:,j:j+1])
        out.append(tuple(torch.stack(z,1) for z in zip(*parts)))
    return tuple(torch.cat(z,0).flatten(0,1) for z in zip(*out))


def new_readout(m,data):
    h,k,_,_,_=data
    return Readout(h.size(-1),k.size(-1))


def optimize(head,data,mode,n,seed,offset):
    rng=torch.Generator().manual_seed(seed+offset)
    opt=torch.optim.AdamW(head.parameters(),lr=.0025)
    trace=[]
    h,k,v,b,y=data
    for j in range(n):
        i=torch.randint(len(y),(96,),generator=rng)
        l=F.cross_entropy(head(h[i],k[i],v[i],b[i],mode),y[i])
        assert torch.isfinite(l)
        opt.zero_grad(set_to_none=True);l.backward();opt.step()
        if (j+1)%100==0:
            trace.append(float(l.detach()))
    return trace


@torch.no_grad()
def evaluate(head,data,mode):
    h,k,v,b,y=data
    z=b if head is None else torch.cat([head(h[i],k[i],v[i],b[i],mode)
        for i in torch.arange(len(y)).split(256)])
    return dict(ce=float(F.cross_entropy(z,y)),accuracy=float((z.argmax(-1)==y).float().mean()),targets=len(y))


@torch.no_grad()
def contract(m,head,seq,ctx):
    m.reader=head
    m.mode="top2"
    p,y=seq[:2,:ctx],seq[:2,ctx:]
    s=m.prefill(p)
    before=s.kv.k.clone(),s.kv.v.clone()
    m.predict(s,1); m.predict(s,3)
    assert torch.equal(s.kv.k,before[0]) and torch.equal(s.kv.v,before[1])
    d=m.predict(s)
    try:
        m.accept(replace(s),d,y[:,:1])
    except ValueError:
        pass
    else:
        raise AssertionError("stale snapshot accepted")
    ref,after=m.score(p,y)
    parity=0.
    for j in range(y.size(1)):
        t=y.clone();t[:,j:]=(t[:,j:]+7)%len(VOCAB)
        changed,_=m.score(p,t)
        assert torch.equal(ref[:,:j+1],changed[:,:j+1])
    generated,greedy,end,tr=m.generate(p,12)
    replay,end2=m.score(p,generated)
    assert torch.equal(greedy,replay) and torch.equal(end.kv.k,end2.kv.k) and torch.equal(end.kv.v,end2.kv.v)
    s=s
    for i in range(y.size(1)):
        d=m.predict(s)
        out=m.accept(s,d,y[:,i:i+1])
        inc=int(s.pending.size(1)+1==m.group)
        assert slots(out)==slots(s)+inc and out.commits==s.commits+inc
        if not inc:
            assert s.kv is out.kv
        else:
            assert torch.equal(out.kv.k[:,:,:-1],s.kv.k) and torch.equal(out.kv.v[:,:,:-1],s.kv.v)
        s=out
    m.mode="native"
    base_logits,control=m.score(p,y)
    adapter_delta=float((ref-base_logits).abs().max())
    assert adapter_delta>1e-7
    assert torch.equal(after.kv.k,control.kv.k) and torch.equal(after.kv.v,control.kv.v)
    h,k,v,b,_=capture(m,seq[:2],ctx,bsize=2)
    flat=head(h,k,v,b,"top2")
    parity=float((flat-ref.flatten(0,1)).abs().max())
    assert parity<3e-5
    l,chosen=head(h,k,v,b,"top2",indices=True)
    row=torch.arange(len(h))
    selected=v.clone(); selected[row,chosen[:,0]]=v.roll(1,0)[row,chosen[:,0]]
    omitted=torch.ones(v.shape[:2],dtype=torch.bool).scatter_(1,chosen,False).long().argmax(1)
    unselected=v.clone(); unselected[row,omitted]=v.roll(1,0)[row,omitted]
    dx=float((l-head(h,k,selected,b,"top2")).abs().max())
    dn=float((l-head(h,k,unselected,b,"top2")).abs().max())
    assert dn==0.
    m.mode="top2"
    return dict(future_leak=0.,greedy_replay_delta=0.,captured_vs_live_delta=parity,
                cache_after_same_accepts_matches_native=True,adapter_logit_delta=adapter_delta,greedy_commit_trace=tr,
                selected_value_delta=dx,unselected_value_delta=dn,
                native_kv_bytes_per_group=(after.kv.k.element_size()*after.kv.k.numel()+after.kv.v.element_size()*after.kv.v.numel())//(len(p)*slots(after)),
                extra_persistent_kv_bytes=0)


@torch.no_grad()
def bench(m,seq,ctx):
    old=m.mode;m.mode="native";s=m.prefill(seq[:1,:ctx]); y=seq[:1,ctx:]
    result={}
    for mode in ("native","local","dense","top2","shifted"):
        m.mode=mode
        def step():
            state=s
            for t in y.split(1,1):
                state=m.accept(state,m.predict(state),t)
        for _ in range(4):
            step()
        samples=[]
        for _ in range(5):
            begin=time.perf_counter()
            for _ in range(20):
                step()
            samples.append((time.perf_counter()-begin)*1000/(20*y.numel()))
        result[mode]=median(samples)
    m.mode=old
    return result


def main(a):
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    ck=torch.load(a.base,weights_only=True,map_location="cpu")
    m=StreamingReadout(**ck["config"]).eval()
    m.load_state_dict(ck["state_dict"],strict=True)
    m.requires_grad_(False)
    assert ck["alphabet"]==VOCAB and m.group==4
    train,test=(alice if a.book=="alice" else oz)(a.text)
    train_rows=windows(train,48 if a.smoke else TRAIN_N,64+N_Y,46829)
    held={c:windows(test,8 if a.smoke else n,c+N_Y,48701+c,exclude=train) for c,n in TEST_N.items()}
    if a.load:
        saved=torch.load(a.load,weights_only=True)
        assert saved["base_sha256"]==hashlib.sha256(a.base.read_bytes()).hexdigest() and saved["mode"]=="top2"
        seq=encode(held[64][:2])
        head=new_readout(m,capture(m,seq,64)).eval()
        head.load_state_dict(saved["reader"],strict=True)
        r=contract(m,head,seq,64)
        print(json.dumps(dict(contract=r,cpu_batch1_ms_per_char=None if a.no_timing else bench(m,seq,64)),
                         indent=2,allow_nan=False))
        return
    print("capture: train",flush=True,file=__import__("sys").stderr)
    fit=capture(m,encode(train_rows),64)
    scores={}
    for c,s in held.items():
        print("capture:",c,flush=True,file=__import__("sys").stderr)
        scores[c]=capture(m,encode(s),c)
    rows=[]
    for seed in SEEDS[:1] if a.smoke else SEEDS:
        torch.manual_seed(seed)
        start=new_readout(m,fit).eval()
        warm=optimize(start,fit,"dense",2 if a.smoke else 100,seed,9134)
        for arm in ARMS:
            head=deepcopy(start)
            loss=optimize(head,fit,arm,2 if a.smoke else 300,seed,28913)
            scores_out={c:evaluate(head,feat,arm) for c,feat in scores.items()}
            print(seed,arm,scores_out[64],flush=True,file=__import__("sys").stderr)
            item=dict(seed=seed,arm=arm,warm=warm,adapt=loss,scores=scores_out)
            if seed==SEEDS[0] and arm=="top2":
                item["contract"]=contract(m,head,encode(held[64]),64)
                if not a.no_timing and not a.smoke:
                    item["cpu_batch1_ms_per_char"]=bench(m,encode(held[64]),64)
                if a.save and not a.smoke:
                    torch.save(dict(base_sha256=hashlib.sha256(a.base.read_bytes()).hexdigest(),
                                    seed=seed,mode=arm,reader=head.state_dict()),a.save)
            rows.append(item)
    print(json.dumps(dict(base_sha256=hashlib.sha256(a.base.read_bytes()).hexdigest(),
        corpus_sha256=hashlib.sha256(a.text.read_bytes()).hexdigest(),torch_version=torch.__version__,
        smoke=a.smoke,params=sum(p.numel() for p in start.parameters()),train_chars=TRAIN_N*N_Y if not a.smoke else len(fit[-1]),
        native={c:evaluate(None,feat,"native") for c,feat in scores.items()},runs=rows),indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("book",choices=("alice","oz"))
    p.add_argument("text",type=Path)
    p.add_argument("base",type=Path)
    p.add_argument("--save",type=Path)
    p.add_argument("--load",type=Path)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--no-timing",action="store_true")
    main(p.parse_args())
