"""Multikey retrieval from streamed RecGen KV, with surgical slot interventions."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

from looped_photon_v05_recgen_cache import KV
from looped_photon_v07_model import slots
from open_looped_photon_kv_repair import AcceptedWrite, VOCAB

VALUES=[VOCAB.index(x) for x in "uvwxyz"]
FILL=[VOCAB.index(x) for x in "ghijklmnopqrst "]
SEEDS=(1501,1517,1531)


class AddressWrite(AcceptedWrite):
    write=True
    tail_scale=2.
    key_scale=0.

    def accept(self,s,d,t):
        out=super().accept(s,d,t)
        if not self.key_scale or out.commits==s.commits:
            return out
        # The first observed token is an address feature at the completed group.
        # Nothing rewrites historical slots or adds a new slot.
        first=s.pending[:,:1]
        old=out.kv.k[:,:,-1,:]
        emb=self.embed(first)[:,0]
        emb=F.normalize(emb,dim=-1)*(emb.size(-1)**.5)*self.key_scale
        emb=F.pad(emb,(old.size(1)*old.size(2)-emb.size(-1),0))
        update=(old+emb.reshape_as(old)).unsqueeze(2)
        return replace(out,kv=KV(torch.cat((out.kv.k[:,:,:-1,:],update),2),out.kv.v))


class QueryReader(nn.Module):
    def __init__(self,model,tied=False):
        super().__init__()
        self.tied=tied
        d0,d2=model.core.d0,model.core.d2
        if not tied:
            self.q=nn.Sequential(nn.LayerNorm(d0),nn.Linear(d0,32),nn.GELU(),nn.Linear(32,24))
            self.k=nn.Sequential(nn.LayerNorm(d2),nn.Linear(d2,32),nn.GELU(),nn.Linear(32,24))
        self.v=nn.Sequential(nn.LayerNorm(d2),nn.Linear(d2,48),nn.GELU(),nn.Linear(48,32))
        self.head=nn.Sequential(nn.Linear(32,48),nn.GELU(),nn.Linear(48,len(VOCAB)))

    def forward(self,q,k,v,base):
        if self.tied:
            # A positional subspace of each K, never a positional slot index.
            att=(12.*(F.normalize(q,dim=-1)[:,None] * F.normalize(k[...,-q.size(-1):],dim=-1)).sum(-1)).softmax(-1)
        else:
            att=((self.q(q)[:,None]*self.k(k)).sum(-1)/24**.5).softmax(-1)
        value=(att[...,None]*self.v(v)).sum(1)
        return base+self.head(value), att


def data(n,seed,delay,keys):
    g=torch.Generator().manual_seed(seed)
    nkeys=len(keys)
    nslots=2+8+delay
    x=torch.tensor(FILL)[torch.randint(len(FILL),(n,nslots*4),generator=g)]
    pos=torch.rand(n,8,generator=g).argsort(dim=1)[:,:nkeys]+2
    k=torch.tensor([VOCAB.index(c) for c in keys])[None].expand(n,-1)
    y=torch.randint(len(VALUES),(n,nkeys),generator=g)
    alt=(y+torch.randint(1,len(VALUES),(n,nkeys),generator=g))%len(VALUES)
    row=torch.arange(n)[:,None]
    x[row,pos*4]=k
    x[row,pos*4+3]=torch.tensor(VALUES)[y]
    # Values are iid (duplicates allowed). Query and order carry no answer.
    return x,k,torch.tensor(VALUES)[y],torch.tensor(VALUES)[alt],pos


def subset(s,ix):
    return replace(s,kv=KV(s.kv.k[ix],s.kv.v[ix]),top=s.top[ix],fine=s.fine[ix],
                   pending=s.pending[ix],previous=s.previous[ix])


def feed_query(m,s,q):
    s2=m.accept(s,m.predict(s),q)
    assert s2.kv is s.kv and s2.commits==s.commits
    return s2


def features(m,s,q):
    s=feed_query(m,s,q)
    d=m.predict(s)
    k,v=(part.transpose(1,2).flatten(2) for part in (s.kv.k,s.kv.v))
    return m.embed(q)[:,0],k,v,d.logits[:,0]


@torch.no_grad()
def materialize(m,ds,do_swaps):
    x,q,y,alt,pos=ds
    tables=[]
    for ix in torch.arange(len(x)).split(64):
        xr,qr,yr,ar,pr=[z[ix] for z in ds]
        b,k=qr.shape
        s=m.prefill(xr[:,:8])
        donor_key=[];donor_val=[]
        for i in range(8,xr.size(1)):
            d=m.predict(s)
            old=s
            s=m.accept(s,d,xr[:,i:i+1])
            if i%4==3:
                assert slots(s)==slots(old)+1 and s.commits==old.commits+1
                assert torch.equal(s.kv.k[:,:,:-1],old.kv.k) and torch.equal(s.kv.v[:,:,:-1],old.kv.v)
                if do_swaps and i<40:
                    hit=pr==i//4
                    tok=torch.where(hit.any(1), (ar*hit).sum(1),xr[:,i])
                    alternate=m.accept(old,d,tok[:,None])
                    donor_key.append(alternate.kv.k[:,:,-1,:])
                    donor_val.append(alternate.kv.v[:,:,-1,:])
            else:
                assert old.kv is s.kv
        row=torch.arange(b).repeat_interleave(k)
        a=subset(s,row)
        query=qr.reshape(-1,1)
        f=features(m,a,query)
        # Change the query, with the exact same committed KV.
        q2=qr.roll(-1,1).reshape(-1,1)
        # Remove any differential remote information from the model and reader.
        no=replace(a,kv=None,top=m.core.start_coarse.expand_as(a.top))
        no=m.accept(no,m.predict(no),query)
        nd=m.predict(no)
        blank=(m.embed(query)[:,0],torch.zeros_like(f[1]),torch.zeros_like(f[2]),nd.logits[:,0])
        table=dict(normal=f,y=yr.flatten(),loc=pr.flatten(),blank=blank)
        if do_swaps:
            table["query_swap"]=features(m,a,q2)
            table["query_y"]=yr.roll(-1,1).flatten()
            row2=torch.arange(b*k)
            dk=torch.stack(donor_key,dim=2)
            dv=torch.stack(donor_val,dim=2)
            for mode,wanted in (("target",pr),("irrelevant",pr.roll(-1,1))):
                col=wanted.flatten()
                sk,sv=a.kv.k.clone(),a.kv.v.clone()
                sk[row2,:,col,:]=dk[row,:,col-2,:]
                sv[row2,:,col,:]=dv[row,:,col-2,:]
                mutated=replace(a,kv=KV(sk,sv))
                table[mode]=features(m,mutated,query)
            table["target_y"]=ar.flatten()
            table["width"]=torch.full((b*k,),k)
            # Forward through actual greedy accept in evaluation (no target).
            table["greedy_state"]=a
            table["greedy_query"]=query
        tables.append(table)
    names=set(tables[0])-{"greedy_state","greedy_query"}
    out={}
    for name in names:
        t=tables[0][name]
        out[name]=tuple(torch.cat([r[name][j] for r in tables]) for j in range(len(t))) if isinstance(t,tuple) else torch.cat([r[name] for r in tables])
    if do_swaps:
        out["live"]=[(t["greedy_state"],t["greedy_query"]) for t in tables]
    return out


def train(reader,datasets,seed,steps):
    opt=torch.optim.AdamW(reader.parameters(),lr=.002)
    g=torch.Generator().manual_seed(seed+994)
    for j in range(steps):
        o=datasets[j%len(datasets)]
        ix=torch.randint(len(o["y"]),(64,),generator=g)
        pred,_=reader(*(k[ix] for k in o["normal"]))
        loss=F.cross_entropy(pred,o["y"][ix])
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


@torch.no_grad()
def evaluate(m,r,d,skip_live=False):
    normal,attn=r(*d["normal"])
    y=d["y"]
    a=normal.argmax(-1)
    t=r(*d["target"])[0].argmax(-1)
    i=r(*d["irrelevant"])[0].argmax(-1)
    q=r(*d["query_swap"])[0].argmax(-1)
    z=r(*d["blank"])[0].argmax(-1)
    f=lambda b:float(b.float().mean())
    out=dict(n=len(y),accuracy=f(a==y),both_original_and_target_correct=f((a==y)&(t==d["target_y"])),
        target_flip_correct=f(t==d["target_y"]),irrelevant_unchanged=f(i==a),
        original_and_irrelevant_correct=f((i==y)&(a==y)),query_changed_correct=f(q==d["query_y"]),
        all_keys_exact=f((a==y).reshape(-1,int(d["width"][0])).all(1)),
        attention_correct=f(attn.argmax(-1)==d["loc"]),no_kv=f(z==y),
        ce=float(F.cross_entropy(normal,y)))
    out["accuracy_by_ordered_key"]=(a==y).reshape(-1,int(d["width"][0])).float().mean(0).tolist()
    if not skip_live:
        first=[]
        for s,query in d["live"]:
            state=feed_query(m,s,query)
            decision=m.predict(state)
            k,v=(part.transpose(1,2).flatten(2) for part in (state.kv.k,state.kv.v))
            token=r(m.embed(query)[:,0],k,v,decision.logits[:,0])[0].argmax(-1,keepdim=True)
            accepted=m.accept(state,decision,token)
            assert accepted.kv is state.kv and torch.equal(accepted.pending[:,-1:],token)
            first.append(token[:,0])
        assert torch.equal(torch.cat(first),a)
    return out


def main(a):
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    ck=torch.load(a.base,weights_only=True,map_location="cpu")
    m=AddressWrite(**ck["config"]).eval().requires_grad_(False)
    m.load_state_dict(ck["state_dict"],strict=True)
    assert ck["alphabet"]==VOCAB and m.group==4
    h=hashlib.sha256(a.base.read_bytes()).hexdigest()
    if a.load:
        ckpt=torch.load(a.load,weights_only=True,map_location="cpu")
        assert ckpt["base_sha256"]==h and ckpt["config"]==ck["config"]
        m.key_scale=ckpt["key_scale"]
        reader=QueryReader(m,ckpt.get("tied",False)).eval()
        reader.load_state_dict(ckpt["state_dict"],strict=True)
        held=materialize(m,data(32,62201,16,"abcd"),True)
        unseen=materialize(m,data(32,62317,16,"cdef"),True)
        print(json.dumps(dict(key_scale=m.key_scale,tied=reader.tied,quick_fresh_far=evaluate(m,reader,held),
                              quick_fresh_unseen=evaluate(m,reader,unseen)),indent=2))
        return
    rows=[]
    for scale in a.key_scales:
        m.key_scale=scale
        tr=[materialize(m,data(384,25100+l,l,"abcd"),False) for l in (2,6)]
        labels=[("in_dist",6,"abcd"),("far",16,"abcd"),("farther",32,"abcd"),
                ("unseen_keys",16,"cdef")]
        tests={name:materialize(m,data(112,45400+i,l,keys),True) for i,(name,l,keys) in enumerate(labels)}
        for seed in SEEDS:
            torch.manual_seed(seed)
            reader=QueryReader(m,a.tied).eval()
            train(reader,tr,seed,a.steps)
            out={name:evaluate(m,reader,ds,skip_live=name not in ("far","unseen_keys")) for name,ds in tests.items()}
            if a.save and seed==SEEDS[0]:
                fn=Path(f"{a.save}-k{scale:g}.pt")
                torch.save(dict(state_dict=reader.state_dict(),base_sha256=h,config=ck["config"],seed=seed,key_scale=scale,
                                trained_keys="abcd",tied=a.tied),fn)
                reread=QueryReader(m,a.tied).eval()
                reread.load_state_dict(torch.load(fn,weights_only=True)["state_dict"],strict=True)
                assert evaluate(m,reread,tests["far"])==out["far"]
                sh=hashlib.sha256(fn.read_bytes()).hexdigest()
            else:
                sh=None
            rows.append(dict(key_scale=scale,seed=seed,metrics=out,reader_checkpoint_sha256=sh))
            print(scale,seed,[(k,round(v["accuracy"],3),round(v["irrelevant_unchanged"],3)) for k,v in out.items()],file=sys.stderr,flush=True)
    print(json.dumps(dict(base_sha256=h,steps=a.steps,torch_version=torch.__version__,
                          tied=a.tied,reader_params=sum(t.numel() for t in reader.parameters()),runs=rows),
                     indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("--steps",type=int,default=600)
    p.add_argument("--key-scales",type=float,nargs="+",default=[0.,2.])
    p.add_argument("--save",type=Path)
    p.add_argument("--load",type=Path)
    p.add_argument("--tied",action="store_true")
    main(p.parse_args())
