"""Targeted training of the existing two-slot native RecGen readout."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

import kv_native_stream_readout as base
from kv_oracle_slot_probe import examples, PHASES, KEYS, VAL
from looped_photon_v07_model import slots
from recgen_commit_write import CommitWriteBridge


class TargetedTop2(base.Readout):
    """Keep the original Q/K projections, Top-2, V mixing and logit residual."""
    def __init__(self,hidden,width,observation):
        super().__init__(hidden,width)
        self.qobs=nn.Sequential(nn.Linear(observation,32),nn.GELU(),nn.Linear(32,16))
        self.kv_extra=nn.Linear(width,16)
        nn.init.zeros_(self.qobs[-1].weight)
        nn.init.zeros_(self.qobs[-1].bias)
        nn.init.zeros_(self.kv_extra.weight)
        nn.init.zeros_(self.kv_extra.bias)
        self.need=nn.Sequential(nn.Linear(hidden+observation,32),nn.GELU(),nn.Linear(32,1))

    def scores(self,h,k,v,b,obs):
        q=self.q(h)+self.qobs(obs)
        kk=self.k(k)+self.kv_extra(v)
        score=(kk*q[:,None]).sum(-1)*.25
        gate=self.need(torch.cat((h,obs),-1)).squeeze(-1)+score.amax(1)
        return score,gate

    def logit(self,h,v,b):
        return b+self.out(torch.cat((h,v),-1))

    def pick(self,f,score):
        h,k,v,b,obs=f
        values,idx=score.topk(2,dim=1)
        v=v.gather(1,idx[:,:,None].expand(-1,-1,v.shape[-1]))
        mix=(values.softmax(1)[:,:,None]*self.v(v)).sum(1)
        return self.logit(h,mix,b),idx

    def forward(self,f):
        h,k,v,b,obs=f
        score,gate=self.scores(*f)
        active=gate>0
        ids=score.topk(2,dim=1).indices
        if not bool(active.any()):
            return b,ids,gate
        out=b.clone()
        out[active]=self.pick(tuple(x[active] for x in f),score[active])[0]
        return out,ids,gate


class TargetedBridge(CommitWriteBridge):
    def __init__(self,*,policy="blend",**config):
        super().__init__(policy=policy,**config)
        self.targeted=None

    def features(self,s,d):
        recent=torch.cat((s.previous,s.pending),dim=1)[:,-4:]
        assert recent.size(1)==4
        obs=self.embed(recent).flatten(1)
        return d.token_hidden[:,0],base.flatten(s.kv.k)[:,:-2],base.flatten(s.kv.v)[:,:-2],d.logits[:,0],obs

    def predict(self,s,depth=None):
        d=super().predict(s,depth)
        if self.targeted is None or slots(s)<4:
            return d
        logits,_,_=self.targeted(self.features(s,d))
        return replace(d,logits=logits[:,None])


def weight_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@torch.no_grad()
def collect(m,x,t=None,y=None,phase=None,with_neg=False):
    pos=[];miss=[];post=[]
    for js in torch.arange(len(x)).split(64):
        b=x[js]
        s=m.prefill(b[:,:126])
        def take(s,z):
            for one in z.split(1,1):
                s=m.accept(s,m.predict(s),one)
            return s
        p=take(s,b[:,126:])
        d=m.predict(p)
        pos.append(m.features(p,d))
        if with_neg:
            # The alternative key is absent from *both inserted records*.
            # Using digit-free carrier windows makes it absent from all other slots too.
            keys_idx=1 if phase==3 else 2
            ix=4*t[js]+keys_idx
            original=b[:,126]
            assert torch.equal(b[torch.arange(len(b)),ix],original)
            recs=b.reshape(len(b),32,4)
            key_slots=recs[:,:,keys_idx]
            absent=(KEYS[None,None]==key_slots[:,:,None]).any(1).logical_not()
            assert absent.any(1).all()
            priority=(torch.arange(len(KEYS))[None,:]+js[:,None])%len(KEYS)
            picked=priority.masked_fill(~absent,-1).argmax(1)
            z=b[:,126:].clone();z[:,0]=KEYS[picked]
            q=take(s,z)
            miss.append(m.features(q,m.predict(q)))
            after=m.accept(p,d,VAL[y[js],None])
            post.append(m.features(after,m.predict(after)))
    cat=lambda parts:tuple(torch.cat(v,0) for v in zip(*parts)) if parts else None
    return cat(pos),cat(miss),cat(post)


def cat(a):
    return tuple(torch.cat(v,0) for v in zip(*a))


def idx(t,i):
    return tuple(z[i] for z in t)


def corpus_rows(text,n,width,seed,exclude=None):
    # To make a missing-key negative exact, no record-key digits may occur in the carrier.
    candidates=base.windows(text,min(n*2,len(text)-width+1),width,seed,exclude=exclude)
    out=[s for s in candidates if not any(c in s for c in "2468")][:n]
    assert len(out)==n
    return out


def fit(net,data,missing,post,text,seed,steps):
    x,target,y=data
    opt=torch.optim.AdamW(net.parameters(),lr=.0025)
    rng=torch.Generator().manual_seed(seed+53597)
    trace=[]
    for j in range(steps[0]+steps[1]):
        i=torch.randint(len(y),(64,),generator=rng)
        f=idx(x,i); h,k,v,b,obs=f
        t=target[i];y0=VAL[y[i]]
        sc,g=net.scores(*f)
        k0=torch.arange(len(i))
        oracle=net.logit(h,net.v(v[k0,t]),b)
        route=F.cross_entropy(sc,t)
        answer=F.cross_entropy(oracle,y0)
        end=answer if j<steps[0] else F.cross_entropy(net.pick(f,sc)[0],y0)+.5*answer
        neg=cat([idx(z,torch.randint(len(z[0]),(16,),generator=rng)) for z in (missing,post,text)])
        ns,ng=net.scores(*neg)
        gate=F.softplus(-g).mean()+F.softplus(ng).mean()
        calibration=F.softplus(2-sc[k0,t]).mean()+F.softplus(2+ns.amax(1)).mean()
        l=end+route+gate+.25*calibration
        assert torch.isfinite(l)
        opt.zero_grad(set_to_none=True);l.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),4.,error_if_nonfinite=True);opt.step()
        if j+1 in steps or j+1==sum(steps) or (j+1)%100==0:
            trace.append(dict(step=j+1,loss=float(l.detach()),rank=float(route.detach()),gate=float(gate.detach())))
    return trace


@torch.no_grad()
def tests(net,old,f,native,src,y,neg,post):
    h,k,v,b,obs=f; n=len(y)//3
    rr=torch.arange(n);t=src[:n]
    gold=VAL[y]
    z,ids,g=net(f)
    a=z.argmax(1)
    def replace_values(p,q,where,src_k,src_v):
        kh=p.clone();vh=q.clone()
        kh[rr,where]=src_k[rr,where];vh[rr,where]=src_v[rr,where]
        return net((h[:n],kh,vh,b[:n],obs[:n]))[0].argmax(1)
    # Replacing one native source in the same observed history. Hold recipient direct logits fixed.
    removed=replace_values(k[:n],v[:n],t,native[1],native[2])
    donor=replace_values(k[:n],v[:n],t,k[n:2*n],v[n:2*n])
    # Discover the unrelated edit from the raw inserted record positions passed as metadata.
    unrelated=neg["decoy"]
    dec=replace_values(k[:n],v[:n],unrelated,k[2*n:],v[2*n:])
    base_a=old(h[:2*n],k[:2*n],v[:2*n],b[:2*n],"top2").argmax(1)
    hit=(a==gold)
    mask=(ids[:2*n]==src[:2*n,None]).any(1)
    p=lambda x:float(x.float().mean())
    return dict(count=n,base_paired=p((base_a[:n]==gold[:n])&(base_a[n:]==gold[n:2*n])),
                paired=p(hit[:n]&hit[n:2*n]),single=p(hit[:2*n]),gate_activation=p(g[:2*n]>0),
                top2_hit=p(mask),active_and_hit=p(mask&(g[:2*n]>0)),
                target_only_pair=p(hit[:n]&(donor==gold[n:2*n])),
                native_source_swap_accuracy=p(removed==gold[:n]),
                unrelated_unchanged_correct=p(hit[:n]&(dec==a[:n])),
                absent_activation=p(net.scores(*neg["features"])[1]>0),
                post_activation=p(net.scores(*post)[1]>0))


@torch.no_grad()
def ordinary(net,data,target):
    z,_,gate=net(data)
    native=F.cross_entropy(data[3],target)
    new=F.cross_entropy(z,target)
    return dict(count=len(target),activation=float((gate>0).float().mean()),
                base_ce=float(native),gated_ce=float(new),delta=float(new-native))


@torch.no_grad()
def contract(m,head,x):
    m.targeted=head
    s=m.prefill(x)
    d=m.predict(s)
    m.targeted=None
    db=m.predict(s)
    expected,_,gate=head(m.features(s,db))
    mismatch=float((d.logits[:,0]-expected).abs().max())
    assert mismatch<3e-5
    delta=float((d.logits-db.logits).abs().max())
    m.targeted=head
    shadow=replace(s)
    try:
        m.accept(shadow,d,d.logits[:,0].argmax(1,keepdim=True))
    except ValueError:
        pass
    else:
        raise AssertionError("accepted stale decision")
    old=s.kv.k.clone(),s.kv.v.clone()
    y,log,end,tr=m.generate(x,8)
    lp,rv=m.score(x,y)
    assert torch.equal(s.kv.k,old[0]) and torch.equal(s.kv.v,old[1])
    assert torch.equal(lp,log) and torch.equal(rv.kv.k,end.kv.k) and torch.equal(rv.kv.v,end.kv.v)
    assert end.commits-s.commits==2
    alt=y.clone();alt[:,1:]=(alt[:,1:]+1)%len(base.VOCAB)
    changed,_=m.score(x,alt)
    assert torch.equal(changed[:,:2],log[:,:2])
    m.targeted=None
    return dict(replay_delta=0.,future_leak=0.,stale_rejected=True,old_slots_immutable=True,
                actual_logits_delta=delta,live_capture_delta=mismatch,active_rows=int((gate>0).sum()),
                generated_commits=end.commits-s.commits)


def main(a):
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    ck=torch.load(a.base,weights_only=True,map_location="cpu")
    oldck=torch.load(a.prior,weights_only=True,map_location="cpu")
    digest=weight_sha(a.base)
    assert ck["arm"]=="B" and ck["alphabet"]==base.VOCAB and oldck["base_sha256"]==digest
    m=TargetedBridge(**ck["config"]).eval()
    native=TargetedBridge(policy="native",**ck["config"]).eval()
    for one in (m,native):
        one.load_state_dict(ck["state_dict"],strict=True);one.requires_grad_(False)
    tr,te=(base.alice if a.book=="alice" else base.oz)(a.text)
    train_rows=corpus_rows(tr,16 if a.smoke else 256,128,80318)
    test_rows=corpus_rows(te,8 if a.smoke else 128,128,80461,exclude=tr)
    plain_tr=base.encode(base.windows(tr,16 if a.smoke else 256,129,622151))
    plain_te=base.encode(base.windows(te,8 if a.smoke else 256,129,622171,exclude=tr))
    otr,_,_=collect(m,plain_tr[:,:128])
    ote,_,_=collect(m,plain_te[:,:128])
    splits={}
    for phase,position in PHASES.items():
        print(a.book,phase,"capture",file=sys.stderr,flush=True)
        x,_,t,y=examples(train_rows,position,180781,False)
        ft,neg,ps=collect(m,x,t,y,position,True)
        xx,_,tt,yy=examples(test_rows,position,190147,True)
        z,ng,pt=collect(m,xx,tt,yy,position,True)
        prior,_,_=collect(native,xx[:len(test_rows)])
        n=len(test_rows)
        raw=xx[:n].reshape(n,32,4)
        alt=xx[2*n:].reshape(n,32,4)
        dec=(raw!=alt).any(2)
        assert torch.all(dec.sum(1)==1)
        splits[phase]=dict(ft=ft,t=t,y=y,neg=neg,ps=ps,z=z,tt=tt,yy=yy,
                           ng=dict(features=ng,decoy=dec.long().argmax(1)),pt=pt,prior=prior,x=xx)
    fit_data=(cat([z["ft"] for z in splits.values()]),torch.cat([z["t"] for z in splits.values()]),
              torch.cat([z["y"] for z in splits.values()]))
    h,k,v,b,obs=fit_data[0]
    old=base.Readout(h.size(1),k.size(2)).eval();old.load_state_dict(oldck["reader"],strict=True)
    rows=[]
    for seed in base.SEEDS[:1] if a.smoke else base.SEEDS:
        torch.manual_seed(seed)
        head=TargetedTop2(h.size(1),k.size(2),obs.size(1)).eval()
        inc=head.load_state_dict(old.state_dict(),strict=False)
        assert not inc.unexpected_keys and set(inc.missing_keys)=={k for k in head.state_dict() if k not in old.state_dict()}
        trace=fit(head,fit_data,cat([z["neg"] for z in splits.values()]),cat([z["ps"] for z in splits.values()]),
                  otr,seed,(2,2) if a.smoke else (200,250))
        score={ph:tests(head,old,z["z"],z["prior"],z["tt"],z["yy"],z["ng"],z["pt"]) for ph,z in splits.items()}
        txt=ordinary(head,ote,plain_te[:,128])
        # Verify the actual learned residual on the same stream used by the report.
        first=splits["last"]; xx=first["x"][:4]
        ct=contract(m,head,xx)
        print(a.book,seed,score,txt,file=sys.stderr,flush=True)
        rows.append(dict(seed=seed,trace=trace,phase=score,ordinary=txt,contract=ct))
        if a.save and not a.smoke and seed==base.SEEDS[0]:
            torch.save(dict(base_sha256=digest,mode="targeted-top2-v1",seed=seed,
               observation=obs.size(1),width=k.size(2),hidden=h.size(1),state_dict=head.state_dict()),a.save)
    print(json.dumps(dict(book=a.book,base_sha256=digest,prior_sha256=weight_sha(a.prior),
                          torch_version=torch.__version__,smoke=a.smoke,runs=rows),indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("book",choices=("alice","oz"))
    p.add_argument("text",type=Path)
    p.add_argument("base",type=Path)
    p.add_argument("prior",type=Path)
    p.add_argument("--save",type=Path)
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())
