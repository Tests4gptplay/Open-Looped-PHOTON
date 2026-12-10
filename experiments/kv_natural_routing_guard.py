"""Freeze natural-blend readouts; compare utility-trained abstention and reranking."""
import argparse, hashlib, json, sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from kv_full_value_localize import Writer
from kv_natural_blend_transfer import Head, IDS, SEEDS, POLICIES, records, book, snapshot, label, fit
from kv_native_stream_readout import alice
from kv_top2_width import load_export

GRID=(-1.,-.5,-.25,-.1,0.,.03,.06,.1,.15,.25,.4,.65,1.,1.5,3.,1e6)


def guard_rows(a,old):
    tr,_=alice(a.alice)
    seen={r[1] for k in ("training","training_no_repeat") for r in old[k]}
    n=12 if a.smoke else 256
    m=8 if a.smoke else 96
    result={}
    for mode,j in ((True,221745),(False,221747)):
        candidates=book(tr,(n+m+len(seen)) if not a.smoke else 96,j,mode)
        fresh=[r for r in candidates if r[1] not in seen]
        assert len(fresh)>=n+m,(mode,len(fresh))
        tag="" if mode else "_no_repeat"
        result["guard_fit"+tag]=fresh[:n];result["calibrate"+tag]=fresh[n:n+m]
        seen.update(r[1] for r in fresh[:n+m])
    assert not seen&{r[1] for k in ("alice","oz","lambada","alice_no_repeat","oz_no_repeat") for r in old[k]}
    return result


@torch.no_grad()
def pack(head,f,ds):
    h,kv,b=f; y,src,_=label(ds)
    prior,oldgate=head.choose(f); py=IDS[y[:,0]]
    off=-b.log_softmax(1)[torch.arange(len(h)),py]
    features=[]; gains=[]
    for i in range(0,len(h),32):
        j=min(len(h),i+32); hh=h[i:j]; xx=kv[i:j]; bb=b[i:j]
        n,c,d=xx.shape
        def spread(t):return t[:,None].expand(n,c,t.shape[-1]).reshape(n*c,-1)
        ww,z=head.emit(spread(hh),xx.flatten(0,1),spread(bb))
        zl=z.log_softmax(1)
        actual=-zl.gather(1,py[i:j,None].expand(n,c).reshape(-1,1)).reshape(n,c)
        gains.append(off[i:j,None]-actual)
        probs=ww[:,0].softmax(1)
        basep=bb.log_softmax(1)
        overlap=(zl.exp()*spread(basep)).sum(1)
        gap=(zl.topk(2,1).values[:,0]-zl.topk(2,1).values[:,1])
        first=torch.cat((probs,zl[:,IDS],overlap[:,None],gap[:,None]),1).reshape(n,c,-1)
        loc=hh[:,None].expand(n,c,-1)
        gate=oldgate[i:j,None,None].expand(n,c,1)
        features.append(torch.cat((loc,xx,first,prior[i:j,:,None],gate),2))
    return dict(f=torch.cat(features),gain=torch.cat(gains),off=off,old_score=prior,old_gate=oldgate,source=src)


class RoutingGuard(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.enc=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,64),nn.GELU(),nn.Linear(64,48),nn.GELU())
        self.rank=nn.Linear(48,1)
        self.utility=nn.Linear(48,1)
        nn.init.zeros_(self.rank.weight);nn.init.zeros_(self.rank.bias)
        nn.init.zeros_(self.utility.weight);nn.init.zeros_(self.utility.bias)

    def forward(self,p):
        f=self.enc(p["f"])
        return p["old_score"]+self.rank(f).squeeze(2),self.utility(f).squeeze(2)


def subset(t,i):
    return {k:v[i] for k,v in t.items()}


def train(net,yes,no,seed,steps):
    rng=torch.Generator().manual_seed(seed+501701)
    opt=torch.optim.AdamW(net.parameters(),lr=.0015)
    trace=[]
    for step in range(steps):
        p=subset(yes,torch.randint(len(yes["source"]),(32,),generator=rng))
        n=subset(no,torch.randint(len(no["source"]),(32,),generator=rng))
        s,u=net(p); _,v=net(n)
        gt=p["gain"].clamp(-3.,3.); ng=n["gain"].clamp(-3.,3.)
        # Actual offline log-loss gain, not a repeat-proxy, supervises the gate branch.
        loss=F.cross_entropy(s,p["source"])+.8*F.smooth_l1_loss(u,gt)+.8*F.smooth_l1_loss(v,ng)
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True);opt.step()
        if (step+1)%50==0 or step+1==steps:trace.append([step+1,float(loss.detach())])
    return trace


@torch.no_grad()
def candidates(net,p):
    new,u=net(p)
    a=p["old_score"].argmax(1); b=new.argmax(1); r=torch.arange(len(a))
    return dict(baseline=(a,p["old_gate"]),recalibrate=(a,p["old_gate"]),old_rank_utility=(a,u[r,a]),new_rank_utility=(b,u[r,b]))


def numbers(p,c,t):
    use=c[1]>=t; j=c[0]; r=torch.arange(len(j))
    g=torch.where(use,p["gain"][r,j],0.)
    off=p["off"];new=off-g
    return dict(nll=float(new.mean()),off=float(off.mean()),gain=float(g.mean()),active=float(use.float().mean()),
            hit=float((j==p["source"]).float().mean()),active_hit=float((use&(j==p["source"])).float().mean()),
            per_row=new.tolist(),off_rows=off.tolist(),mask=use.tolist(),selected=j.tolist())


def calibrate(net,p,n):
    pa=candidates(net,p); ne=candidates(net,n)
    out={}
    for mode in pa:
        test=(0.,) if mode=="baseline" else GRID
        rows=[]
        for t in test:
            x=numbers(p,pa[mode],t); y=numbers(n,ne[mode],t)
            if mode=="baseline" or y["gain"]>=-.01:
                rows.append((x["gain"],-y["active"],-t,t,x,y))
        assert rows
        _,_,_,v,x,y=max(rows,key=lambda a:a[:3])
        take=lambda z:{k:v for k,v in z.items() if k not in ("per_row","off_rows","mask","selected")}
        out[mode]=dict(threshold=v,positive=take(x),negative=take(y))
    return out


def main(a):
    torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    base=records(a); extra=guard_rows(a,base)
    h=hashlib.sha256(repr(sorted(base.items())).encode()).hexdigest()
    FSET={}
    for w in POLICIES:
        p=torch.load(a.cache/f"{w}.pt",map_location="cpu",weights_only=True)
        assert p["rows_sha"]==h and p["owner"]==w
        FSET[w]=p["features"]
    src=load_export(a.model)
    m=Writer("blend").eval().requires_grad_(False)
    m.load_state_dict({k:v for k,v in src.state_dict().items() if not k.startswith("extra.")},strict=True)
    ef={}
    for k,rs in extra.items():
        ef[k]=snapshot(m,rs);print(k,len(rs),file=sys.stderr,flush=True)
    t=FSET["native"]["training"]
    rows={**base,**extra}
    feats={**FSET["blend"],**ef}
    report=[]
    target_hash=hashlib.sha256(repr(sorted(extra.items())).encode()).hexdigest()
    a.out.mkdir(parents=True,exist_ok=True)
    for seed in (SEEDS[:1] if a.smoke else SEEDS):
        torch.manual_seed(seed)
        head=Head(t[0].size(1),t[1].size(-1)).eval()
        trace,index=fit(head,FSET,base,seed,2 if a.smoke else 350)
        head.requires_grad_(False)
        ps={k:pack(head,f,rows[k]) for k,f in feats.items() if not k.startswith("training")}
        if not a.smoke:
            prior=json.loads((Path(__file__).resolve().parents[1]/f"results/natural-blend-transfer/seed-{seed}.json").read_text())
            assert index==prior["fit_index_sha"] and trace==prior["trace"]
            old=prior["scores"]["alice"]["blend"]["modes"]["live"]["first_nll"]
            p=ps["alice"]; chosen=p["old_score"].argmax(1)
            live=p["off"]-torch.where(p["old_gate"]>=0,p["gain"][torch.arange(len(chosen)),chosen],0.)
            assert torch.allclose(live,torch.tensor(old),rtol=0,atol=1e-5)
        torch.manual_seed(seed+190)
        guard=RoutingGuard(ps["guard_fit"]["f"].size(2)).eval()
        tr=train(guard,ps["guard_fit"],ps["guard_fit_no_repeat"],seed,2 if a.smoke else 300)
        cal=calibrate(guard,ps["calibrate"],ps["calibrate_no_repeat"])
        rs={}
        for k in ("alice","oz","lambada","alice_no_repeat","oz_no_repeat"):
            p=ps[k]; vv=candidates(guard,p)
            rs[k]={mode:numbers(p,c,cal[mode]["threshold"]) for mode,c in vv.items()}
            if (p["source"]>=0).all():
                rr=torch.arange(len(p["source"]))
                # Forced source attains a distinct oracle; fixed ceiling has future labels and is not inference.
                rs[k]["oracle_gain"]=float(p["gain"][rr,p["source"]].mean())
            rs[k]["off_or_any_gain_ceiling"]=float(p["gain"].amax(1).clamp_min(0).mean())
        rec=dict(seed=seed,reader_fit_sha=index,trace=tr,calibration=cal,scores=rs)
        (a.out/f"seed-{seed}.json").write_text(json.dumps(rec,separators=(",",":"),allow_nan=False)+"\n")
        report.append(seed)
        print("done",seed,file=sys.stderr,flush=True)
    meta={k:[x[0] for x in rs] for k,rs in extra.items()}
    print(json.dumps(dict(seeds=report,source_sha=h,extra_sha=target_hash,extra_ids=meta,torch=torch.__version__,smoke=a.smoke),indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("alice","oz","lambada","model","cache","out"):p.add_argument(k,type=Path)
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())
