"""Locked structured-record feasibility experiment: composite keys at variable locations."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

from kv_multikey import AcceptedWrite, QueryReader, SEEDS, subset
from looped_photon_v05_recgen_cache import KV
from looped_photon_v07_model import slots
from open_looped_photon_kv_repair import VOCAB

ALPHABET=torch.tensor([VOCAB.index(c) for c in "abcdefgh"])
MARK=VOCAB.index(":")
MODES=("fixed","unordered","ordered")


def code(emb, ordered):
    if ordered:
        w=emb.size(-1)//2
        return torch.cat((F.normalize(emb[:,0],dim=-1)[:,:w],
                          F.normalize(emb[:,1],dim=-1)[:,:w]),dim=-1)
    return F.normalize(emb[:,0],dim=-1)+F.normalize(emb[:,1],dim=-1)


class CompositeWrite(AcceptedWrite):
    write=True
    tail_scale=0.
    mode="ordered"

    def accept(self,s,d,t):
        out=super().accept(s,d,t)
        if out.commits==s.commits:
            return out
        obs=torch.cat((s.pending,t),dim=1)
        has=obs.eq(MARK)
        assert (has.sum(1)<=1).all()
        start=has.long().argmax(1) if self.mode!="fixed" else torch.zeros(len(obs),dtype=torch.long)
        ix=(start[:,None]+torch.arange(1,4)[None,:])%4
        fields=obs.gather(1,ix)
        key=code(self.embed(fields[:,:2]),self.mode!="unordered")
        val=self.embed(fields[:,2])
        def add(cache,vec):
            slot=cache[:,:,-1,:]
            dim=slot.shape[1]*slot.shape[2]
            normalized=F.normalize(vec,dim=-1)*vec.size(-1)**.5*2
            padded=F.pad(normalized,(dim-vec.size(-1),0))
            new=slot+(padded*has.any(1,keepdim=True)).reshape_as(slot)
            return torch.cat((cache[:,:,:-1,:],new[:,:,None,:]),dim=2)
        return replace(out,kv=KV(add(out.kv.k,key),add(out.kv.v,val)))


def dataset(n,seed,delay,partition,rots,mark=True):
    gen=torch.Generator().manual_seed(seed)
    triples=torch.tensor([(a,b,c) for a in range(8) for b in range(8) for c in range(8)
                          if len({a,b,c})==3 and (a+b)%2==(a+c)%2==partition])
    a,b,c=triples[torch.randint(len(triples),(n,),generator=gen)].unbind(1)
    pairs=torch.stack((torch.stack((a,b),1),torch.stack((b,a),1),
                       torch.stack((a,c),1),torch.stack((c,a),1)),1)
    assert bool(((pairs.sum(-1)%2)==partition).all())
    query=ALPHABET[pairs]
    y=torch.randint(len(ALPHABET),(n,4),generator=gen)
    alt=(y+torch.randint(1,len(ALPHABET),(n,4),generator=gen))%len(ALPHABET)
    x=ALPHABET[torch.randint(len(ALPHABET),(n,4*(10+delay)),generator=gen)]
    slots_=torch.rand(n,8,generator=gen).argsort(1)[:,:4]+2
    offset=torch.tensor(rots)[torch.randint(len(rots),(n,4),generator=gen)]
    row=torch.arange(n)[:,None]
    x[row,slots_*4+offset]=MARK if mark else ALPHABET[torch.randint(len(ALPHABET),(n,4),generator=gen)]
    x[row,slots_*4+(offset+1)%4]=query[:,:,0]
    x[row,slots_*4+(offset+2)%4]=query[:,:,1]
    x[row,slots_*4+(offset+3)%4]=ALPHABET[y]
    assert torch.equal(query[:,::2], query[:,1::2].flip(-1))
    return x,query,ALPHABET[y],ALPHABET[alt],slots_,(offset+3)%4


def live_query(m,s,query):
    for i in range(query.size(1)):
        old=s
        s=m.accept(s,m.predict(s),query[:,i:i+1])
        assert old.kv is s.kv and s.commits==old.commits
    return s


def read_in(m,s,query,shape=None):
    state=live_query(m,s,query)
    d=m.predict(state)
    key=code(m.embed(query),m.mode!="unordered")
    if s.kv is None:
        k,v=shape
        k,v=torch.zeros_like(k),torch.zeros_like(v)
    else:
        k,v=(x.transpose(1,2).flatten(2) for x in (s.kv.k,s.kv.v))
    return (key,k,v,d.logits[:,0]),state,d


def group(m,s,x):
    for i in range(4):
        b=m.predict(s)
        old=s
        s=m.accept(s,b,x[:,i:i+1])
        if i<3:
            assert old.kv is s.kv
    assert s.commits==old.commits+1 and slots(s)==slots(old)+1
    assert torch.equal(s.kv.k[:,:,:-1],old.kv.k) and torch.equal(s.kv.v[:,:,:-1],old.kv.v)
    return s


@torch.no_grad()
def capture(m,data_,audit):
    allrows=[]
    for ix in torch.arange(len(data_[0])).split(64):
        x,keys,y,alt,location,value_offset=[t[ix] for t in data_]
        b=len(x)
        s=m.prefill(x[:,:8])
        sk=[];sv=[]
        for i in range(2,x.size(1)//4):
            raw=x[:,4*i:4*i+4]
            if audit and i<10:
                match=location.eq(i)
                normal=group(m,s,raw)
                if match.any():
                    row,col=match.nonzero(as_tuple=True)
                    swapped=raw.clone()
                    swapped[row,value_offset[row,col]]=alt[row,col]
                    new=group(m,s,swapped)
                else:
                    new=normal
                sk.append(new.kv.k[:,:,-1,:]);sv.append(new.kv.v[:,:,-1,:])
                s=normal
            else:
                s=group(m,s,raw)
        index=torch.arange(b).repeat_interleave(4)
        st=subset(s,index)
        q=keys.reshape(-1,2)
        f,live,d=read_in(m,st,q)
        tab=dict(f=f,y=y.flatten(),want_slot=location.flatten())
        if audit:
            zstate=replace(st,kv=None,top=m.core.start_coarse.expand_as(st.top))
            tab["no_kv"]=read_in(m,zstate,q,f[1:3])[0]
            tab["reverse"]=read_in(m,st,q.flip(-1))[0]
            tab["reverse_y"]=y[:,[1,0,3,2]].flatten()
            tab["target_y"]=alt.flatten()
            k,v=torch.stack(sk,2),torch.stack(sv,2)
            for label,positions in (("target",location),("other",location.roll(-1,1))):
                column=positions.flatten()
                copyk,copyv=st.kv.k.clone(),st.kv.v.clone()
                row=torch.arange(len(index))
                copyk[row,:,column,:]=k[index,:,column-2,:]
                copyv[row,:,column,:]=v[index,:,column-2,:]
                tab[label]=read_in(m,replace(st,kv=KV(copyk,copyv)),q)[0]
            tab["live"]=(live,d)
        allrows.append(tab)
    names=set(allrows[0])-{"live"}
    out={}
    for name in names:
        t=allrows[0][name]
        out[name]=tuple(torch.cat([r[name][i] for r in allrows]) for i in range(len(t))) if isinstance(t,tuple) else torch.cat([x[name] for x in allrows])
    if audit:
        out["live"]=[x["live"] for x in allrows]
    return out


@torch.no_grad()
def score(m,reader,d,real=False):
    l,w=reader(*d["f"])
    y=d["y"]
    a=l.argmax(-1)
    t=reader(*d["target"])[0].argmax(-1)
    u=reader(*d["other"])[0].argmax(-1)
    v=reader(*d["reverse"])[0].argmax(-1)
    z=reader(*d["no_kv"])[0].argmax(-1)
    rev=d["reverse_y"]
    cond=y!=rev
    assert cond.any()
    if real:
        i=0
        for s,decision in d["live"]:
            tok=a[i:i+s.pending.size(0),None]
            n=m.accept(s,decision,tok)
            assert s.kv is n.kv and torch.equal(n.pending[:,-1:],tok)
            i+=len(tok)
        assert i==len(y)
    mean=lambda x:float(x.float().mean())
    return dict(positions=len(y),answer=mean(a==y),all_four=mean((a==y).reshape(-1,4).all(1)),
                target_pair_correct=mean((a==y)&(t==d["target_y"])),irrelevant_unchanged=mean(u==a),
                irrelevant_and_correct=mean((u==a)&(a==y)),reversal_distinct_n=int(cond.sum()),
                reversal_both_correct=mean(((a==y)&(v==rev))[cond]),no_kv=mean(z==y),
                attention_target=mean(w.argmax(-1)==d["want_slot"]),ce=float(F.cross_entropy(l,y)))


def fit(m,reader,data_,step,seed):
    opt=torch.optim.AdamW(reader.parameters(),lr=.002)
    rng=torch.Generator().manual_seed(seed+1121)
    for j in range(step):
        d=data_[j%len(data_)]
        ii=torch.randint(len(d["y"]),(64,),generator=rng)
        l=reader(*(r[ii] for r in d["f"]))[0]
        loss=F.cross_entropy(l,d["y"][ii])
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


def main(p):
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    base=torch.load(p.base,map_location="cpu",weights_only=True)
    hh=hashlib.sha256(p.base.read_bytes()).hexdigest()
    m=CompositeWrite(**base["config"]).eval().requires_grad_(False)
    m.load_state_dict(base["state_dict"],strict=True)
    if p.load:
        d=torch.load(p.load,weights_only=True)
        assert d["base_sha256"]==hh and d["config"]==base["config"]
        m.mode=d["mode"]
        reader=QueryReader(m,True).eval()
        reader.load_state_dict(d["state_dict"],strict=True)
        f=capture(m,dataset(32,62631,12,1,[3]),True)
        print(json.dumps(score(m,reader,f,True),indent=2))
        return
    rows=[]
    for mode in p.modes:
        m.mode=mode
        tr=[capture(m,dataset(256,1702+j,j,0,[0,1,2]),False) for j in (2,4)]
        cases=(("seen_grammar",4,0,[0,1,2],True),("unseen_pairs",4,1,[0,1,2],True),
               ("unseen_rotation_far",12,1,[3],True),("without_marker",12,1,[3],False))
        ev={name:capture(m,dataset(96,7651+lag,lag,part,rots,mark),True)
            for name,lag,part,rots,mark in cases}
        for seed in SEEDS:
            torch.manual_seed(seed)
            reader=QueryReader(m,True).eval()
            fit(m,reader,tr,p.steps,seed)
            result={k:score(m,reader,v,real=k=="unseen_rotation_far") for k,v in ev.items()}
            fn=None
            if p.save and seed==SEEDS[0]:
                fn=Path(f"{p.save}-{mode}.pt")
                torch.save(dict(config=base["config"],base_sha256=hh,mode=mode,seed=seed,state_dict=reader.state_dict()),fn)
                other=QueryReader(m,True).eval()
                other.load_state_dict(torch.load(fn,weights_only=True)["state_dict"],strict=True)
                assert score(m,other,ev["unseen_rotation_far"],True)==result["unseen_rotation_far"]
            rows.append(dict(mode=mode,seed=seed,results=result,
                             adapter_sha256=hashlib.sha256(fn.read_bytes()).hexdigest() if fn else None))
            print(mode,seed,[round(v["answer"],3) for v in result.values()],file=sys.stderr,flush=True)
    print(json.dumps(dict(torch_version=torch.__version__,base_sha256=hh,steps=p.steps,runs=rows),indent=2,allow_nan=False))


if __name__=="__main__":
    q=argparse.ArgumentParser()
    q.add_argument("base",type=Path)
    q.add_argument("--steps",type=int,default=600)
    q.add_argument("--modes",nargs="+",choices=MODES,default=list(MODES))
    q.add_argument("--save",type=Path)
    q.add_argument("--load",type=Path)
    main(q.parse_args())
