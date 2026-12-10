"""Separate coarse-memory sufficiency, learned block selection and fine rereading."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

from kv_composite_keys import group, live_query
from kv_multikey import subset, SEEDS
from looped_photon_v05_recgen_cache import KV
from open_looped_photon_kv_repair import AcceptedWrite, VOCAB

def ids(s):
    return torch.tensor([VOCAB.index(c) for c in s])

E,R,V,L,FILL=map(ids,("abcdef","ghi","uvwxyz","op","jklmnqrst "))


def dataset(n,seed,delay,shift):
    record_shift,query_shift=(shift,shift) if isinstance(shift,bool) else shift
    rng=torch.Generator().manual_seed(seed)
    pick=torch.rand(n,6,generator=rng).argsort(1)[:,:4]
    rel=torch.rand(n,4,3,generator=rng).argsort(2)[:,:,:2]
    entity=E[pick.repeat_interleave(2,dim=1)]
    relation=R[rel.reshape(n,8)]
    vi=torch.randint(6,(n,8),generator=rng)
    val=V[vi]
    newer=V[(vi+torch.randint(1,6,(n,8),generator=rng))%6]
    links=L[torch.randint(2,(n,8),generator=rng)]
    roles=torch.stack((entity,relation,links,val),2)
    perm=torch.tensor([[0,1,2,3],[3,2,1,0],[1,3,2,0]])
    template=torch.randint(2,(n,8),generator=rng)
    if record_shift: template.fill_(2)
    order=perm[template]
    record=roles.gather(2,order)
    x=FILL[torch.randint(len(FILL),(n,14+delay,4),generator=rng)]
    places=torch.rand(n,12,generator=rng).argsort(1)[:,:8]+2
    row=torch.arange(n)[:,None]
    x[row,places]=record
    # Always query two competing properties of the same entity in each context.
    e=torch.randint(4,(n,1),generator=rng)
    ask=2*e+torch.tensor([[0,1]])
    q0,q1=entity.gather(1,ask),relation.gather(1,ask)
    q4=torch.full_like(q0,VOCAB.index("?"))
    q=torch.stack((q0,q1,q4),2)
    permq=torch.tensor([[0,1,2],[1,2,0],[2,0,1]])
    qtype=torch.randint(2,ask.shape,generator=rng)
    if query_shift: qtype.fill_(2)
    q=q.gather(2,permq[qtype])
    assert torch.equal(entity.gather(1,ask)[:,0],entity.gather(1,ask)[:,1])
    assert torch.all(relation.gather(1,ask)[:,0]!=relation.gather(1,ask)[:,1])
    return x,q,places.gather(1,ask),val.gather(1,ask),newer.gather(1,ask),order.eq(3).long().argmax(2).gather(1,ask)


@torch.no_grad()
def capture(m,ds,audit):
    rows=[]
    for ix in torch.arange(len(ds[0])).split(48):
        x,q,slot,y,alt,vpos=[v[ix] for v in ds]
        st=m.prefill(x[:,:2].flatten(1))
        ck=[];cv=[];rx=[]
        for j in range(2,x.size(1)):
            old=st
            st=group(m,old,x[:,j])
            if audit and j<14:
                raw=x[:,j].clone()
                ri,qi=(slot==j).nonzero(as_tuple=True)
                if len(ri):
                    raw[ri,vpos[ri,qi]]=alt[ri,qi]
                    donor=group(m,old,raw)
                else:
                    donor=st
                ck.append(donor.kv.k[:,:,-1,:])
                cv.append(donor.kv.v[:,:,-1,:])
                rx.append(raw)
        n,k=slot.shape
        row=torch.arange(n).repeat_interleave(k)
        s=subset(st,row)
        qe=q.reshape(n*k,3)
        index=slot.flatten()
        def read(s0,raw):
            live=live_query(m,s0,qe)
            logits=m.predict(live).logits[:,0]
            k,v=(p.transpose(1,2).flatten(2) for p in (s0.kv.k,s0.kv.v))
            return (m.embed(qe),k,v,m.embed(raw),logits)
        raw=x[row]
        out=dict(inputs=read(s,raw),truth=y.flatten(),index=index)
        if audit:
            sk,sv=torch.stack(ck,2),torch.stack(cv,2)
            sr=torch.stack(rx,1)
            dest=torch.arange(len(row))
            for name,pos in (("target",index),("other",slot.flip(1).flatten())):
                k,v=s.kv.k.clone(),s.kv.v.clone()
                k[dest,:,pos,:]=sk[row,:,pos-2,:]
                v[dest,:,pos,:]=sv[row,:,pos-2,:]
                raw2=raw.clone()
                raw2[dest,pos,:]=sr[row,pos-2,:]
                out[name]=read(replace(s,kv=KV(k,v)),raw2)
            out["alt"]=alt.flatten()
        rows.append(out)
    return {k:tuple(torch.cat([o[k][j] for o in rows]) for j in range(len(rows[0][k]))) if isinstance(rows[0][k],tuple)
            else torch.cat([o[k] for o in rows]) for k in rows[0]}


class Reader(nn.Module):
    def __init__(self,d0,d2,mode):
        super().__init__()
        self.mode=mode
        self.query=nn.Sequential(nn.Linear(3*d0,48),nn.GELU(),nn.Linear(48,32))
        self.k=nn.Sequential(nn.LayerNorm(d2),nn.Linear(d2,48),nn.GELU(),nn.Linear(48,32))
        self.v=nn.Sequential(nn.LayerNorm(d2),nn.Linear(d2,48),nn.GELU(),nn.Linear(48,32))
        self.out=nn.Sequential(nn.Linear(32,48),nn.GELU(),nn.Linear(48,len(VOCAB)))
        if mode=="learned_write":
            self.write=nn.Sequential(nn.Linear(4*d0,64),nn.GELU(),nn.Linear(64,2*d2))
        elif mode=="raw":
            self.write=nn.Sequential(nn.Linear(5*d0,64),nn.GELU(),nn.Linear(64,2*d2))

    def memory(self,q,k,v,raw,base):
        qry=self.query(q.flatten(1))
        if self.mode=="learned_write":
            sk,sv=self.write(raw.flatten(2)).chunk(2,-1)
            k,v=k+sk,v+sv
        elif self.mode=="raw":
            local=raw.flatten(2).unsqueeze(2).expand(-1,-1,4,-1)
            k,v=self.write(torch.cat((local,raw),dim=-1)).chunk(2,-1)
        return qry,k,v,base

    def forward(self,q,k,v,raw,base,keep=None):
        qry,k,v,base=self.memory(q,k,v,raw,base)
        save_k=k
        if self.mode=="raw":
            k=k.flatten(1,2)
            v=v.flatten(1,2)
            if keep is not None:
                keep=keep.repeat_interleave(4,dim=1)
        score=(qry[:,None]*self.k(k)).sum(-1)/(32**.5)
        if keep is not None:
            score=score.masked_fill(~keep,-torch.inf)
        weights=score.softmax(-1)
        return base+self.out((weights.unsqueeze(-1)*self.v(v)).sum(1)),weights,save_k


class Index(nn.Module):
    def __init__(self,d0,d2):
        super().__init__()
        self.q=nn.Linear(3*d0,12)
        self.k=nn.Sequential(nn.LayerNorm(d2),nn.Linear(d2,12))

    def forward(self,q,k):
        return (self.q(q.flatten(1))[:,None]*self.k(k)).sum(-1)/(12**.5)


def fit(reader,idx,sets,steps,seed):
    g=torch.Generator().manual_seed(seed+3007)
    opt=torch.optim.AdamW(reader.parameters(),lr=.002)
    for j in range(steps):
        x=sets[j%len(sets)]
        i=torch.randint(len(x["truth"]),(64,),generator=g)
        l=reader(*(t[i] for t in x["inputs"]))[0]
        ce=F.cross_entropy(l,x["truth"][i])
        assert torch.isfinite(ce)
        opt.zero_grad(set_to_none=True);ce.backward();opt.step()
    if idx is not None:
        opt=torch.optim.AdamW(idx.parameters(),lr=.002)
        for j in range(300):
            x=sets[j%len(sets)]
            i=torch.randint(len(x["truth"]),(64,),generator=g)
            fin=tuple(t[i] for t in x["inputs"])
            with torch.no_grad():
                _,teacher,k=reader(*fin)
            # Train only the cheap indexer on frozen dense attention. No slot labels.
            loss=F.kl_div(idx(fin[0],k).log_softmax(-1),teacher,reduction="batchmean")
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()


def mask(ind,slots):
    v=torch.zeros(len(ind),slots,dtype=torch.bool)
    v.scatter_(1,ind,True)
    return v


@torch.no_grad()
def evaluate(readers,d):
    n=len(d["truth"])
    allow=lambda t: float(t.float().mean())
    out={}
    for variant,size in (("fixed",0),("learned",0),("learned",1),("learned",2),("learned",4),("learned",8),
                         ("raw_all",0),("oracle_coarse",0),("oracle_raw",0),("indexed_raw",2)):
        ans=[];h=[];sparse=None
        for case in ("inputs","target","other"):
            inp=d[case]; N=inp[1].size(1)
            if variant.startswith("oracle"):
                sparse=mask(d["index"][:,None],N)
            elif size:
                k=readers["learned"].memory(*inp)[1]
                top=readers["index"](inp[0],k).topk(size,dim=1).indices
                sparse=mask(top,N)
            else:
                sparse=None
            key=("raw" if variant in ("raw_all","oracle_raw","indexed_raw")
                 else "learned" if variant in ("learned","oracle_coarse") else "fixed")
            logits,attention,_=readers[key](*inp,sparse)
            ans.append(logits.argmax(-1))
            if case=="inputs":
                h.append(torch.ones(n,dtype=torch.bool) if sparse is None else sparse[torch.arange(n),d["index"]])
                att=attention.reshape(n,N,-1).sum(-1)
                out[f"{variant}:{size}"]=dict(answer=allow(ans[0]==d["truth"]),hit=allow(h[0]),
                    best_attention_target=allow(att.argmax(-1)==d["index"]))
        label=f"{variant}:{size}"
        out[label].update(both_target=allow((ans[0]==d["truth"])&(ans[1]==d["alt"])),
                          irrelevant_unchanged=allow(ans[2]==ans[0]),
                          original_and_irrelevant_correct=allow((ans[2]==ans[0])&(ans[0]==d["truth"])),
                          correct_when_recalled=float((ans[0]==d["truth"])[h[0]].float().mean()) if h[0].any() else None,
                          correct_when_missed=float((ans[0]==d["truth"])[~h[0]].float().mean()) if (~h[0]).any() else None)
    return out


def create(m):
    d0,d2=m.core.d0,m.core.d2
    return dict(fixed=Reader(d0,d2,"fixed"),learned=Reader(d0,d2,"learned_write"),
                raw=Reader(d0,d2,"raw"),index=Index(d0,d2))


def main(a):
    torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    c=torch.load(a.base,map_location="cpu",weights_only=True)
    m=AcceptedWrite(**c["config"]).eval().requires_grad_(False)
    m.load_state_dict(c["state_dict"],strict=True)
    m.write=True;m.tail_scale=0.
    h=hashlib.sha256(a.base.read_bytes()).hexdigest()
    if a.load:
        p=torch.load(a.load,weights_only=True);assert p["base_sha256"]==h
        rd=create(m)
        for k,v in rd.items():v.load_state_dict(p["models"][k],strict=True)
        if a.isolate_layout:
            views={"familiar":(False,False),"record_only":(True,False),
                   "query_only":(False,True),"both":(True,True)}
            out={k:evaluate(rd,capture(m,dataset(64,99641,16,v),True)) for k,v in views.items()}
        else:
            out=evaluate(rd,capture(m,dataset(32,99641,12,True),True))
        print(json.dumps(out,indent=2))
        return
    tr=[capture(m,dataset(320,7100+t,t,False),False) for t in (2,6)]
    familiar,shifted=(dataset(96,7312,24,x) for x in (False,True))
    assert all(torch.equal(familiar[i],shifted[i]) for i in (2,3,4))
    tests={"normal":capture(m,dataset(96,7311,6,False),True),
           "far_same_layout":capture(m,familiar,True), "far_layout":capture(m,shifted,True)}
    result=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        nets=create(m)
        for key in ("fixed","learned","raw"):
            fit(nets[key],nets["index"] if key=="learned" else None,tr,a.steps,seed)
        metrics={name:evaluate(nets,ds) for name,ds in tests.items()}
        result.append(dict(seed=seed,metrics=metrics))
        print(seed,[(k,round(v["answer"],3)) for k,v in metrics["far_layout"].items()],file=sys.stderr,flush=True)
        if a.save and seed==SEEDS[0]:
            torch.save(dict(models={k:v.state_dict() for k,v in nets.items()},seed=seed,base_sha256=h),a.save)
            copy=create(m)
            cache=torch.load(a.save,weights_only=True)
            for k,v in copy.items():v.load_state_dict(cache["models"][k],strict=True)
            assert evaluate(nets,tests["far_layout"])==evaluate(copy,tests["far_layout"])
    print(json.dumps(dict(base_sha256=h,torch_version=torch.__version__,steps=a.steps,index_steps=300,runs=result),indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("--steps",type=int,default=600)
    p.add_argument("--save",type=Path)
    p.add_argument("--load",type=Path)
    p.add_argument("--isolate-layout",action="store_true")
    main(p.parse_args())
