"""Separate accepted-slot persistence, address selection, and full-value output."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

from kv_capacity_width import Wide
from kv_native_stream_readout import VOCAB, alice, oz, encode
from kv_targeted_top2 import corpus_rows
from kv_top2_width import load_export
from open_looped_photon_kv_repair import AcceptedWrite

KEYS=torch.tensor([VOCAB.index(c) for c in "2468"])
VAL=torch.tensor([VOCAB.index(c) for c in "aehiknrt"])
GROUPS=torch.tensor([4,7,10,13,16,19,22])
SEEDS=(1501,1517,1531)
FIELDS={"inside":(2,4,5),"boundary":(3,5,7)}


class Writer(AcceptedWrite,Wide):
    def __init__(self,policy):
        Wide.__init__(self,2)
        self.write=policy=="blend"
        self.reencode=self.write


def make(rows,phase,seed,edit):
    gen=torch.Generator().manual_seed(seed)
    n=len(rows); r=torch.arange(n)
    x=encode(rows)
    dest=torch.rand((n,len(GROUPS)),generator=gen).argsort(1)[:,:2]
    src=GROUPS[dest[:,0]]; foil=GROUPS[dest[:,1]]
    tags=torch.rand((n,4),generator=gen).argsort(1)[:,:2]
    values=torch.randint(8,(n,3),generator=gen)
    other=torch.randint(8,(n,3),generator=gen)
    layout="2:.;..; " if phase=="inside" else ":2;. .;."
    assert len(layout)==8
    template=encode([layout]).expand(n,-1).clone()
    why=0 if phase=="inside" else 1
    def put(dst,k,val):
        p=4*dst[:,None]+torch.arange(8)
        rec=template.clone()
        rec[:,why]=KEYS[k]
        rec[:,list(FIELDS[phase])]=VAL[val]
        x[r[:,None],p]=rec
    put(src,tags[:,0],values);put(foil,tags[:,1],other)
    x[:,-4:]=encode([" ?"+VOCAB[k]+"?" for k in KEYS[tags[:,0]]])
    assert not (src==foil).any() and torch.equal(x[:,-2],KEYS[tags[:,0]])
    out=[x]; labels=[values]
    if edit:
        for i,j in enumerate(FIELDS[phase]):
            alt=x.clone(); y=values.clone()
            y[:,i]=(y[:,i]+torch.randint(1,8,(n,),generator=gen))%8
            alt[r,4*src+j]=VAL[y[:,i]]
            assert (alt!=x).sum(1).eq(1).all() and torch.equal(alt[:,-32:],x[:,-32:])
            out.append(alt); labels.append(y)
        alt=x.clone(); j=FIELDS[phase][-1]
        alt[r,4*foil+j]=VAL[(other[:,-1]+1)%8]
        assert (alt!=x).sum(1).eq(1).all()
        out.append(alt); labels.append(values)
    m=len(out)
    return torch.cat(out),src.repeat(m),foil.repeat(m),torch.cat(labels),tags.repeat((m,1))


@torch.no_grad()
def capture(model,data):
    x,src,foil,y,keys=data
    feats=[]
    for t in x.split(48):
        s=model.prefill(t)
        assert s.commits==32 and s.pending.size(1)==0
        d=model.predict(s)
        k=s.kv.k.transpose(1,2).flatten(2)
        v=s.kv.v.transpose(1,2).flatten(2)
        assert torch.equal(s.previous,t[:,-4:])
        feats.append((torch.cat((k,v),-1),model.embed(s.previous[:,2]),d.token_hidden[:,0]))
    kv,q,h=(torch.cat(v,0) for v in zip(*feats))
    return kv,q,h,src,foil,y,keys


class Probe(nn.Module):
    def __init__(self,d,q,h,s):
        super().__init__()
        self.key=nn.Sequential(nn.LayerNorm(2*d),nn.Linear(2*d,64),nn.GELU(),nn.Linear(64,5))
        self.query=nn.Linear(q,4)
        self.value=nn.Sequential(nn.LayerNorm(s*d),nn.Linear(s*d,96),nn.GELU(),nn.Linear(96,24))
        self.local=nn.Sequential(nn.Linear(h,64),nn.GELU(),nn.Linear(64,24))
        self.span=s

    def value_at(self,kv,first):
        r=torch.arange(len(first))[:,None]
        return self.value(kv[r,first[:,None]+torch.arange(self.span)].flatten(1)).reshape(-1,3,8)

    def route(self,kv,q):
        # Score every adjacent pair, then read its two source slots.
        cand=torch.cat((kv[:,:-1],kv[:,1:]),2)
        tag=self.key(cand)
        query=self.query(q)
        wanted=query.argmax(1)+1
        score=tag.log_softmax(-1).gather(-1,wanted[:,None,None].expand(-1,tag.size(1),-1)).squeeze(-1)
        return score.argmax(1),tag,query


def train(probe,data,seed,steps):
    kv,q,h,src,foil,y,keys=data
    rng=torch.Generator().manual_seed(seed+12281)
    opt=torch.optim.AdamW(probe.parameters(),lr=.003)
    trace=[]
    for j in range(steps):
        i=torch.randint(len(y),(64,),generator=rng); r=torch.arange(len(i))
        _,tag,query=probe.route(kv[i],q[i])
        # Marker labels supervise addressing, never enter route at inference.
        labels=torch.zeros(tag.shape[:2],dtype=torch.long)
        labels[r,src[i]]=keys[i,0]+1
        labels[r,foil[i]]=keys[i,1]+1
        tag_ce=F.cross_entropy(tag.flatten(0,1),labels.flatten(),weight=torch.tensor([1.,16.,16.,16.,16.]))
        qs=F.cross_entropy(query,keys[i,0])
        r0=probe.value_at(kv[i],src[i])
        local=probe.local(h[i]).reshape(-1,3,8)
        loss=tag_ce+qs+F.cross_entropy(r0.flatten(0,1),y[i].flatten())+F.cross_entropy(local.flatten(0,1),y[i].flatten())
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(probe.parameters(),3.,error_if_nonfinite=True)
        opt.step()
        if (j+1)%50==0 or j+1==steps:
            trace.append([j+1,float(loss.detach())])
    return trace


def ratio(x):
    return float(x.float().mean())


@torch.no_grad()
def report(head,data,n):
    kv,q,h,src,foil,y,keys=data
    r=torch.arange(n)
    picked,tag,quer=head.route(kv,q)
    oracle=head.value_at(kv,src).argmax(-1)
    pretty=head.value_at(kv,picked).argmax(-1)
    wrong=head.value_at(kv,foil).argmax(-1)
    local=head.local(h).reshape(-1,3,8).argmax(-1)
    exact=lambda t:(t==y).all(1)
    result={"full_oracle":ratio(exact(oracle)[:4*n]),"full_learned":ratio(exact(pretty)[:4*n]),
            "full_local":ratio(exact(local)[:4*n]),"full_foil":ratio(exact(wrong)[:4*n]),
            "route_both_slots":ratio(picked[:4*n]==src[:4*n]),
            "query_identity":ratio(quer[:4*n].argmax(1)==keys[:4*n,0]),
            "oracle_each":(oracle[:4*n]==y[:4*n]).float().mean(0).tolist(),
            "per_field":{}}
    for j in range(3):
        ii=(j+1)*n+r
        # Hold the recipient query and *all* other slots fixed.
        patch=kv[:n].clone()
        span=src[:n,None]+torch.arange(head.span)
        patch[r[:,None],span]=kv[ii[:,None],span]
        swapped=head.value_at(patch,src[:n]).argmax(-1)
        oracle_pair=exact(oracle)[:n]&exact(oracle)[ii]
        result["per_field"][j]=dict(exact_oracle_pair=ratio(oracle_pair),
            exact_learned_pair=ratio(exact(pretty)[:n]&exact(pretty)[ii]),
            exact_value_only_pair=ratio(exact(oracle)[:n]&(swapped==y[ii]).all(1)))
    result["decoy_edit_held"]=ratio(exact(pretty)[:n]&(pretty[4*n:]==pretty[:n]).all(1))
    result["decoy_route_same"]=ratio(picked[4*n:]==picked[:n])
    return result


@torch.no_grad()
def report_following(head,data,n):
    # This arm is a true-address diagnostic only. A learned adjacent pair at
    # the final two slots cannot legally take a third slot, and is not scored.
    kv,_,_,src,_,y,_=data
    oracle=head.value_at(kv,src).argmax(-1)
    hit=(oracle==y).all(1)
    out=dict(full_oracle=ratio(hit[:4*n]),oracle_each=(oracle[:4*n]==y[:4*n]).float().mean(0).tolist(),per_field={})
    r=torch.arange(n)
    span=src[:n,None]+torch.arange(3)
    for j in range(3):
        ii=(j+1)*n+r
        patch=kv[:n].clone()
        patch[r[:,None],span]=kv[ii[:,None],span]
        swapped=head.value_at(patch,src[:n]).argmax(-1)
        out["per_field"][j]=dict(exact_oracle_pair=ratio(hit[:n]&hit[ii]),
            exact_value_only_pair=ratio(hit[:n]&(swapped==y[ii]).all(1)))
    return out


@torch.no_grad()
def changes(f,n):
    kv,_,_,src,_,_,_=f
    original=kv[:n];r=torch.arange(n)
    keep=(torch.arange(kv.size(1))[None,:]>=src[:n,None]+2)
    ans=[]
    for j in range(3):
        alt=kv[r+(j+1)*n]
        mask=(alt!=original).any(2)
        s=src[:n]
        first=mask[r,s];second=mask[r,s+1];third=mask[r,s+2]
        ans.append(dict(same_first=ratio(~first),same_second=ratio(~second),
                       same_exact_pair=ratio(~first&~second),same_including_following=ratio(~first&~second&~third),
                       later_changes=ratio((mask&keep).any(1)),
                       max_exact_pair_abs_delta=float((alt[r[:,None],s[:,None]+torch.arange(2)]-
                                              original[r[:,None],s[:,None]+torch.arange(2)]).abs().max())))
    return ans


def main(a):
    torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    m=Writer(a.policy).eval().requires_grad_(False)
    saved=load_export(a.model)
    fresh={k:v for k,v in saved.state_dict().items() if not k.startswith("extra.")}
    m.load_state_dict(fresh,strict=True)
    tr,ah=alice(a.alice); _,oh=oz(a.oz)
    n=8 if a.smoke else 48
    trr=corpus_rows(tr,16 if a.smoke else 384,128,813789)
    test=corpus_rows(ah,n,128,816033,exclude=tr)+corpus_rows(oh,n,128,816051,exclude=tr)
    assert not set(trr)&set(test) and len(test)==2*n
    ftr=capture(m,make(trr,a.phase,861147,False))
    print(a.policy,a.phase,"train captured",file=sys.stderr,flush=True)
    ftest=capture(m,make(test,a.phase,861149,True))
    print(a.policy,a.phase,"held captured",file=sys.stderr,flush=True)
    results=[]
    for seed in (SEEDS[:1] if a.smoke else SEEDS):
        rep={}
        for span in (2,3):
            torch.manual_seed(seed)
            head=Probe(ftr[0].size(-1),ftr[1].size(-1),ftr[2].size(-1),span).eval()
            trace=train(head,ftr,seed,2 if a.smoke else 250)
            # The 3-slot score is an oracle-only diagnostic, not a change to Top-2.
            allr=report(head,ftest,len(test)) if span==2 else report_following(head,ftest,len(test))
            rep[span]=dict(trace=trace,results=allr)
        results.append(dict(seed=seed,spans=rep))
    print(json.dumps(dict(writer=a.policy,layout=a.phase,pairs_per_field=len(test),fit=len(trr),writer_dig=hashlib.sha256(a.model.read_bytes()).hexdigest(),
          kv_counterfactuals=changes(ftest,len(test)),runs=results,torch=torch.__version__,smoke=a.smoke),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("alice","oz","model"): p.add_argument(k,type=Path)
    p.add_argument("policy",choices=("native","blend"))
    p.add_argument("phase",choices=("inside","boundary"))
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())
