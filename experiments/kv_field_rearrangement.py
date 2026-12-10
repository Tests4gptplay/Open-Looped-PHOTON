"""Matched dense shadow readers: order-sensitive vs permutation-invariant fields."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F

from kv_coarse_fine_index import dataset
from kv_composite_keys import group, live_query
from kv_multikey import SEEDS
from looped_photon_v07_model import slots
from open_looped_photon_kv_repair import AcceptedWrite, VOCAB


class DenseProbe(nn.Module):
    def __init__(self,emb,mode):
        super().__init__()
        self.mode=mode
        self.emb=nn.Embedding.from_pretrained(emb,freeze=True)
        self.feature=nn.Sequential(nn.Linear(emb.size(1),32),nn.GELU(),nn.Linear(32,32))
        self.q=nn.Sequential(nn.LayerNorm(96),nn.Linear(96,64),nn.GELU(),nn.Linear(64,16))
        self.kv=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,64),nn.GELU(),nn.Linear(64,32))
        if mode=="raw":
            self.raw=nn.Sequential(nn.LayerNorm(160),nn.Linear(160,64),nn.GELU(),nn.Linear(64,32))
        self.pred=nn.Sequential(nn.Linear(16,64),nn.GELU(),nn.Linear(64,len(VOCAB)))

    def summarize(self,e):
        if self.mode=="flat":
            return e.flatten(-2)
        stats=(e.sum(-2),e.amax(-2),e.amin(-2))
        if e.size(-2)==4:
            stats+=((e*e).sum(-2),)
        return torch.cat(stats,dim=-1)

    def committed(self,groups):
        e=self.feature(self.emb(groups))
        pool=self.summarize(e)
        if self.mode=="raw":
            p=pool.unsqueeze(-2).expand(*e.shape[:-1],pool.size(-1))
            return self.raw(torch.cat((e,p),dim=-1)).chunk(2,-1)
        return self.kv(pool).chunk(2,-1)

    def from_kv(self,k,v,q,only=None):
        qv=self.q(self.summarize(self.feature(self.emb(q))))
        if self.mode=="raw":
            score=(qv[:,None,None,:]*k).sum(-1)/4.
            block=score.logsumexp(-1)
            if only is not None:
                score=score.masked_fill(~only[:,:,None],-torch.inf)
            w=score.flatten(1).softmax(-1)
            state=(w[:,:,None]*v.flatten(1,2)).sum(1)
        else:
            score=(qv[:,None,:]*k).sum(-1)/4.
            block=score
            if only is not None:
                score=score.masked_fill(~only,-torch.inf)
            state=(score.softmax(-1)[:,:,None]*v).sum(1)
        return self.pred(state),block

    def forward(self,record,q,only=None):
        return self.from_kv(*self.committed(record),q,only)


def view(ds):
    x,q,loc,y,alt,pos=ds
    b,j=loc.shape
    return x.repeat_interleave(j,0),q.flatten(0,1),loc.flatten(),y.flatten(),alt.flatten(),pos.flatten()


def train(m,train_sets,seed,steps,use_slot_labels=True):
    gen=torch.Generator().manual_seed(seed+1731)
    opt=torch.optim.AdamW(m.parameters(),lr=.0025)
    traces=[]
    for j in range(steps):
        x,q,gold,y,*_=train_sets[j%len(train_sets)]
        i=torch.randint(len(x),(64,),generator=gen)
        logits,route=m(x[i],q[i])
        answer=F.cross_entropy(logits,y[i])
        aux=F.cross_entropy(route,gold[i])
        loss=answer+(.5*aux if use_slot_labels else 0.)
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if (j+1)%200==0:
            traces.append(dict(step=j+1,answer=float(answer.detach()),route=float(aux.detach())))
    return traces


@torch.no_grad()
def evaluate(m,data,paired=None):
    x,q,gold,y,alt,vpos=data
    i=torch.arange(len(x))
    # Each context supplies the other property of the same entity as unrelated control.
    other=gold.reshape(-1,2).flip(1).flatten()
    other_pos=vpos.reshape(-1,2).flip(1).flatten()
    other_val=alt.reshape(-1,2).flip(1).flatten()
    swapped=x.clone();swapped[i,gold,vpos]=alt
    irrelevant=x.clone();irrelevant[i,other,other_pos]=other_val
    k,v=m.committed(x)
    l,att=m.from_kv(k,v,q)
    a=l.argmax(-1)
    # Insert only the one modified shadow slot; all other K/V are retained.
    def surg(raw,loc):
        kd,vd=m.committed(raw[i,loc][:,None])
        sk,sv=k.clone(),v.clone()
        sk[i,loc]=kd[:,0];sv[i,loc]=vd[:,0]
        return m.from_kv(sk,sv,q)[0].argmax(-1)
    st=surg(swapped,gold);su=surg(irrelevant,other)
    mask=F.one_hot(gold,x.size(1)).bool()
    oracle=m.from_kv(k,v,q,mask)[0].argmax(-1)
    null=m.from_kv(torch.zeros_like(k),torch.zeros_like(v),q)[0].argmax(-1)
    p=lambda x:float(x.float().mean())
    out=dict(count=len(y),answer=p(a==y),route=p(att.argmax(1)==gold),
             oracle_block_answer=p(oracle==y),target_pair=p((a==y)&(st==alt)),
             irrelevant_unchanged=p(a==su),irrelevant_and_correct=p((a==su)&(a==y)),
             no_kv=p(null==y))
    if paired is not None:
        x2,q2,g2,y2,alt2,_=paired
        assert torch.equal(gold,g2) and torch.equal(y,y2) and torch.equal(alt,alt2)
        assert torch.equal(x.sort(-1).values,x2.sort(-1).values)
        assert torch.equal(q.sort(-1).values,q2.sort(-1).values)
        l2=m(x2,q2)[0]
        out["familiar_and_current_correct"]=p((a==y)&(l2.argmax(-1)==y))
        out["same_greedy_as_familiar"]=p(a==l2.argmax(-1))
        out["logit_max_delta_vs_familiar"]=float((l-l2).abs().max())
    return out


@torch.no_grad()
def stream_audit(base,rd,small):
    # Route the two audit rows through public v0.8-B's actual accept entry
    # point. The sidecar is appended after commit, never included in native F2.
    base.write=True
    base.tail_scale=0.
    x,q,*_=small
    x,q=x[:2],q[:2]
    s=base.prefill(x[:,:2].flatten(1))
    k0,v0=rd.committed(x[:,:2])
    shadowk,shadowv=k0,v0
    initial_slots=slots(s)
    for j in range(2,x.size(1)):
        old=s
        s=group(base,s,x[:,j])
        assert slots(s)==slots(old)+1
        oldk,oldv=shadowk,shadowv
        newk,newv=rd.committed(x[:,j:j+1])
        shadowk=torch.cat((oldk,newk),1);shadowv=torch.cat((oldv,newv),1)
        assert torch.equal(shadowk[:,:-1],oldk) and torch.equal(shadowv[:,:-1],oldv)
    end=live_query(base,s,q)
    assert end.kv is s.kv
    stream_logits=rd.from_kv(shadowk,shadowv,q)[0]
    dense_logits=rd(x,q)[0]
    d=float((stream_logits-dense_logits).abs().max())
    assert d<1e-4 and torch.equal(stream_logits.argmax(-1),dense_logits.argmax(-1))
    h=VOCAB.index("a");i=VOCAB.index("b");j=VOCAB.index("c");k=VOCAB.index("d")
    a=torch.tensor([[[h,i,j,k]]]);b=a.clone();b[0,0,0]=i;b[0,0,1]=h
    delta=max(float((u-v).abs().max()) for u,v in zip(rd.committed(a),rd.committed(b)))
    if rd.mode=="set": assert delta<1e-5
    return dict(initial_slots=initial_slots,final_native_slots=slots(s),final_shadow_slots=shadowk.size(1),
                shadow_width=shadowk.size(-1),query_added_slots=slots(end)-slots(s),
                batch_vs_stream_max_logits=d,reversed_same_multiset_kv_delta=delta)


def views(n,seed):
    ds={k:view(dataset(n,seed,24,s)) for k,s in {"familiar":(False,False),"record_only":(True,False),
        "query_only":(False,True),"both":(True,True)}.items()}
    return ds


def main(a):
    torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    w=torch.load(a.base,map_location="cpu",weights_only=True)
    base=AcceptedWrite(**w["config"]).eval().requires_grad_(False)
    base.load_state_dict(w["state_dict"],strict=True)
    emb=base.embed.weight.detach()
    digest=hashlib.sha256(a.base.read_bytes()).hexdigest()
    if a.load:
        ck=torch.load(a.load,weights_only=True);assert ck["base_sha256"]==digest
        r=DenseProbe(emb,ck["mode"]).eval();r.load_state_dict(ck["state"],strict=True)
        test=views(48,81722)
        print(json.dumps(dict(result=evaluate(r,test["both"],test["familiar"]),
                              contract=stream_audit(base,r,test["both"])),indent=2))
        return
    train_data=[view(dataset(384,12319+s,s,False)) for s in (2,6)]
    test=views(112,33171)
    result=[]
    params={}
    for mode in (("set",) if a.answer_only else ("flat","set","raw")):
        for seed in ((SEEDS[0],) if a.answer_only else SEEDS):
            torch.manual_seed(seed)
            m=DenseProbe(emb,mode).eval()
            params[mode]=sum(p.numel() for p in m.parameters() if p.requires_grad)
            trace=train(m,train_data,seed,a.steps,use_slot_labels=not a.answer_only)
            scores={k:evaluate(m,d,test["familiar"] if k!="familiar" else None) for k,d in test.items()}
            audit=stream_audit(base,m,test["both"])
            result.append(dict(mode=mode,seed=seed,metrics=scores,stream=audit,trace=trace))
            print(mode,seed,[round(v["answer"],3) for v in scores.values()],file=sys.stderr,flush=True)
            if a.save and mode=="set" and seed==SEEDS[0]:
                torch.save(dict(base_sha256=digest,mode=mode,seed=seed,state=m.state_dict()),a.save)
                ck=torch.load(a.save,weights_only=True)
                other=DenseProbe(emb,mode).eval()
                other.load_state_dict(ck["state"],strict=True)
                assert evaluate(other,test["both"],test["familiar"])==scores["both"]
    if not a.answer_only: assert params["flat"]==params["set"]
    print(json.dumps(dict(base_sha256=digest,torch_version=torch.__version__,steps=a.steps,answer_only=a.answer_only,params=params,runs=result),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("--steps",type=int,default=800)
    p.add_argument("--save",type=Path)
    p.add_argument("--load",type=Path)
    p.add_argument("--answer-only",action="store_true")
    main(p.parse_args())
