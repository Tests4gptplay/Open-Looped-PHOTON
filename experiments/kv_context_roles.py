"""Can a trainable field parser use observed schema examples without record delimiters?"""
import argparse
from dataclasses import replace
import hashlib
import itertools
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

from kv_composite_keys import code, group, read_in, score
from kv_multikey import QueryReader, AcceptedWrite, subset, SEEDS
from looped_photon_v05_recgen_cache import KV
from open_looped_photon_kv_repair import VOCAB

ALPH=torch.tensor([VOCAB.index(c) for c in "abcdefghijklmnop"])
ROLES=torch.tensor([0]*3+[1]*3+[2]*5+[3]*5)
PERMS=torch.tensor(list(itertools.permutations(range(4))))
PARITY=torch.tensor([sum(p[i]>p[j] for i in range(4) for j in range(i+1,4))%2 for p in PERMS.tolist()])


def episodes(n,seed,delay,odd):
    g=torch.Generator().manual_seed(seed)
    header=ALPH[torch.rand(n,16,generator=g).argsort(1)]
    nq=4
    ng=6+delay
    slots=torch.rand(n,6,generator=g).argsort(1)[:,:nq]
    pairs=torch.rand(n,9,generator=g).argsort(1)
    remaining=pairs[:,nq:].gather(1,torch.randint(9-nq,(n,ng),generator=g))
    remaining.scatter_(1,slots,pairs[:,:nq])
    value=torch.randint(5,(n,ng),generator=g)
    alt=(value+torch.randint(1,5,(n,ng),generator=g))%5
    distract=torch.randint(5,(n,ng),generator=g)
    first=header.gather(1,remaining//3)
    second=header.gather(1,3+remaining%3)
    v=header.gather(1,6+value)
    donor=header.gather(1,6+alt)
    f=header.gather(1,11+distract)
    canonical=torch.stack((first,second,v,f),2)
    p=PERMS[PARITY==int(odd)]
    perm=p[torch.randint(len(p),(n,ng),generator=g)]
    shuffled=canonical.gather(2,perm)
    assert not ((perm==2).sum(-1)!=1).any()
    q=torch.stack((first.gather(1,slots),second.gather(1,slots)),2)
    y=v.gather(1,slots)
    new=donor.gather(1,slots)
    assert torch.all(y!=new)
    return dict(header=header,groups=shuffled,roles=perm,slots=slots,q=q,y=y,new=new)


class Pointer(nn.Module):
    def __init__(self,d,kind):
        super().__init__()
        self.kind=kind
        self.net=nn.Sequential(nn.Linear(d+32,64),nn.GELU(),nn.Linear(64,4))

    def forward(self,record,header,model):
        h=model.embed(header)
        v=model.embed(record)
        similarities=F.normalize(v,dim=-1)@F.normalize(h,dim=-1).transpose(1,2)
        same=record[:,:,None].eq(header[:,None,:]).to(v.dtype)
        if self.kind in ("soft","blind"):
            same=torch.zeros_like(same)
        if self.kind=="blind":
            similarities=torch.zeros_like(similarities)
        return self.net(torch.cat((v,similarities,same),-1))

    def identify(self,record,header,model):
        scores=self(record,header,model).log_softmax(-1)
        # Enforce one token per role, but scores determine the assignment.
        select=scores[:,torch.arange(4)[None,:],PERMS].sum(-1)
        return PERMS[select.argmax(1)].argsort(1)


class RoleWrite(AcceptedWrite):
    write=True
    tail_scale=0.
    mode="ordered"

    def locate(self,x):
        if self.pointer is None:
            # Named oracle control: fixed rule maps exact header membership.
            role=ROLES[(x[:,:,None]==self.header[:,None,:]).long().argmax(-1)]
            return role.argsort(1)
        return self.pointer.identify(x,self.header,self)

    def accept(self,s,d,t):
        out=super().accept(s,d,t)
        if s.commits==out.commits:
            return out
        x=torch.cat((s.pending,t),dim=1)
        ordered=x.gather(1,self.locate(x))
        k=code(self.embed(ordered[:,:2]),True)
        v=self.embed(ordered[:,2])
        def add(arr,vec):
            old=arr[:,:,-1,:]
            width=old.size(1)*old.size(2)
            u=2*F.normalize(vec,dim=-1)*vec.size(-1)**.5
            feat=F.pad(u,(width-vec.size(-1),0)).reshape_as(old)
            return torch.cat((arr[:,:,:-1,:],(old+feat)[:,:,None,:]),dim=2)
        return replace(out,kv=KV(add(out.kv.k,k),add(out.kv.v,v)))


def flatten(d):
    h=d["header"][:,None].expand(-1,d["groups"].size(1),-1)
    return d["groups"].flatten(0,1),h.flatten(0,1),d["roles"].flatten(0,1)


def train_pointer(m,ds,kind,seed):
    torch.manual_seed(seed)
    p=Pointer(m.core.d0,kind)
    opt=torch.optim.AdamW(p.parameters(),lr=.003)
    x,h,role=flatten(ds)
    rng=torch.Generator().manual_seed(seed+91)
    for _ in range(300):
        ix=torch.randint(len(x),(96,),generator=rng)
        loss=F.cross_entropy(p(x[ix],h[ix],m).flatten(0,1),role[ix].flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return p.eval()


@torch.no_grad()
def pointer_measure(m,p,ds,wrong=False):
    x,h,r=flatten(ds)
    if wrong:
        local=ds["header"].roll(1,0)
        h=local[:,None].expand(-1,ds["groups"].size(1),-1).flatten(0,1)
    order=p.identify(x,h,m)
    truth=r.argsort(1)
    return dict(tokens=float((order==truth).float().mean()),
                all_fields=float((order==truth).all(1).float().mean()))


@torch.no_grad()
def capture(m,ds,audit,wrong=False):
    batches=[]
    for ix in torch.arange(len(ds["header"])).split(40):
        q,y,new,where=(ds[k][ix] for k in ("q","y","new","slots"))
        x=ds["groups"][ix]
        role=ds["roles"][ix]
        b=len(ix)
        schema=ds["header"][ix]
        m.header=ds["header"].roll(1,0)[ix] if wrong else schema
        st=m.prefill(schema)
        kk=[];vv=[]
        for j in range(x.size(1)):
            raw=x[:,j]
            n=group(m,st,raw)
            if audit and j<6:
                rows,cols=(where==j).nonzero(as_tuple=True)
                if len(rows):
                    alt=raw.clone()
                    value_pos=role[:,j].eq(2).long().argmax(1)
                    alt[rows,value_pos[rows]]=new[rows,cols]
                    counter=group(m,st,alt)
                else:
                    counter=n
                kk.append(counter.kv.k[:,:,-1,:]);vv.append(counter.kv.v[:,:,-1,:])
            st=n
        ind=torch.arange(b).repeat_interleave(4)
        state=subset(st,ind)
        q=q.reshape(-1,2)
        f,live,decision=read_in(m,state,q)
        tab=dict(f=f,y=y.flatten())
        if audit:
            tab.update(want_slot=(where+4).flatten(),target_y=new.flatten(),live=(live,decision))
            same=torch.arange(b*4)
            kd,vd=torch.stack(kk,2),torch.stack(vv,2)
            for kind,source in (("target",where),("other",where.roll(-1,1))):
                col=source.flatten()
                k,v=state.kv.k.clone(),state.kv.v.clone()
                k[same,:,col+4,:]=kd[ind,:,col,:]
                v[same,:,col+4,:]=vd[ind,:,col,:]
                tab[kind]=read_in(m,replace(state,kv=KV(k,v)),q)[0]
            null=replace(state,kv=None,top=m.core.start_coarse.expand_as(state.top))
            tab["no_kv"]=read_in(m,null,q,f[1:3])[0]
        batches.append(tab)
    return {n:([r[n] for r in batches] if n=="live" else
               tuple(torch.cat([r[n][i] for r in batches]) for i in range(len(batches[0][n])))
               if isinstance(batches[0][n],tuple) else torch.cat([r[n] for r in batches]))
            for n in batches[0]}


@torch.no_grad()
def evaluate(m,r,d):
    logits,attn=r(*d["f"])
    a=logits.argmax(-1)
    flip=r(*d["target"])[0].argmax(-1)
    other=r(*d["other"])[0].argmax(-1)
    y=d["y"]
    f=lambda x:float(x.float().mean())
    i=0
    for s,decision in d["live"]:
        tok=a[i:i+s.pending.size(0),None]
        out=m.accept(s,decision,tok)
        assert out.kv is s.kv and torch.equal(out.pending[:,-1:],tok)
        i+=len(tok)
    assert i==len(y)
    return dict(n=len(y),answer=f(a==y),all_four=f((a==y).reshape(-1,4).all(1)),
                target_pair_correct=f((a==y)&(flip==d["target_y"])),
                irrelevant_unchanged=f(other==a),irrelevant_and_correct=f((other==a)&(a==y)),
                no_kv=f(r(*d["no_kv"])[0].argmax(-1)==y),
                attention_target=f(attn.argmax(-1)==d["want_slot"]))


def main(a):
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    cb=torch.load(a.base,weights_only=True,map_location="cpu")
    m=RoleWrite(**cb["config"]).eval().requires_grad_(False)
    m.load_state_dict(cb["state_dict"],strict=True)
    sha=hashlib.sha256(a.base.read_bytes()).hexdigest()
    if a.load:
        p=torch.load(a.load,weights_only=True)
        assert p["base_sha256"]==sha
        m.pointer=Pointer(m.core.d0,"match").eval()
        m.pointer.load_state_dict(p["pointer"],strict=True)
        reader=QueryReader(m,True).eval()
        reader.load_state_dict(p["reader"],strict=True)
        data=episodes(24,88103,10,True)
        print(json.dumps(dict(parse=pointer_measure(m,m.pointer,data),
                              retrieval=evaluate(m,reader,capture(m,data,True))),indent=2))
        return
    tr=episodes(384,8321,3,False)
    te=episodes(96,51723,10,True)
    train_assignments=set(map(tuple,tr["header"].tolist()))
    test_assignments=set(map(tuple,te["header"].tolist()))
    assert len(test_assignments)==96 and not train_assignments&test_assignments
    # Reader is trained once on oracle-encoded records, then held fixed across
    # all writer-parser conditions. Parser supervision is separate.
    m.pointer=None
    train=capture(m,tr,False)
    torch.manual_seed(1501)
    r=QueryReader(m,True).eval()
    opt=torch.optim.AdamW(r.parameters(),lr=.002)
    gen=torch.Generator().manual_seed(642)
    for _ in range(600):
        ix=torch.randint(len(train["y"]),(64,),generator=gen)
        loss=F.cross_entropy(r(*(x[ix] for x in train["f"]))[0],train["y"][ix])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    result={"oracle":evaluate(m,r,capture(m,te,True))}
    parsers={}
    for kind in ("match","soft","blind"):
        per=[]
        for seed in SEEDS:
            p=train_pointer(m,tr,kind,seed)
            per.append(dict(seed=seed,**pointer_measure(m,p,te)))
            if seed==SEEDS[0]:
                parsers[kind]=p
        result[kind+"_parse_across_seeds"]=per
        m.pointer=parsers[kind]
        result[kind]=evaluate(m,r,capture(m,te,True))
        print(kind,result[kind]["answer"],flush=True,file=sys.stderr)
    m.pointer=parsers["match"]
    result["wrong_schema_parse"]=pointer_measure(m,m.pointer,te,True)
    result["wrong_schema"]=evaluate(m,r,capture(m,te,True,wrong=True))
    if a.save:
        torch.save(dict(base_sha256=sha,pointer=m.pointer.state_dict(),reader=r.state_dict(),seed=SEEDS[0]),a.save)
        payload=torch.load(a.save,weights_only=True)
        assert all(torch.equal(p,payload["pointer"][k]) for k,p in m.pointer.state_dict().items())
    print(json.dumps(dict(base_sha256=sha,torch_version=torch.__version__,train_assignments=len(train_assignments),
                          test_assignments=len(test_assignments),results=result,
                          checkpoint_sha256=hashlib.sha256(a.save.read_bytes()).hexdigest() if a.save else None),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("--save",type=Path)
    p.add_argument("--load",type=Path)
    main(p.parse_args())
