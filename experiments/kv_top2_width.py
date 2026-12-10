"""Capacity-only comparison of two learned Top-2 readers on natural text."""
import argparse
import hashlib
import json
from pathlib import Path
from dataclasses import replace
import random
import re
import sys
from statistics import mean

import torch
from torch import nn
from torch.nn import functional as F

from kv_capacity_width import Wide
from kv_natural_oracle import examples, paired
from kv_native_stream_readout import VOCAB, alice, oz, encode

N=256
WORD=re.compile(r"(?<![a-z])[a-z]{4,12}(?![a-z])")


def book_examples(text,count,seed,negative=False,exclude=""):
    matches=list(WORD.finditer(text))
    rng=random.Random(seed); rng.shuffle(matches)
    out=[]; seen=set()
    for m in matches:
        word=m[0]; prefix=text[max(0,m.start()-N):m.start()]
        if len(prefix)!=N or prefix in seen or (exclude and prefix+word in exclude):
            continue
        pattern=re.compile(r"(?<![a-z])"+word+r"(?![a-z])")
        all_mentions=list(pattern.finditer(prefix))
        if negative:
            if all_mentions:
                continue
            out.append((m.start(),prefix,word,-1,-1,-1))
        else:
            far=[x for x in all_mentions if x.end()<=N-40 and x.start()>=16]
            if not far or len(far)!=len(all_mentions):
                continue
            start=far[-1].start(); src,off=divmod(start,4)
            bad={j for w in all_mentions for j in range(w.start()//4,(w.end()-1)//4+1)}
            def legal(s):
                at=4*s+off
                return 4<=s<54 and s not in bad and prefix[at].isalpha() and prefix[at]!=word[0]
            foil=next((j for t in range(1,5) for j in (src-t,src+t) if legal(j)),None)
            if foil is None:
                continue
            out.append((m.start(),prefix,word,src,foil,off))
        seen.add(prefix)
        if len(out)==count:
            break
    return out


def freeze(text,seed=7407,steps=240):
    torch.manual_seed(seed)
    m=Wide(2)
    opt=torch.optim.AdamW(m.parameters(),lr=.0025)
    tr=encode([text])[0]
    rng=torch.Generator().manual_seed(59031)
    sha=hashlib.sha256()
    for step in range(steps):
        i=torch.randint(len(tr)-20,(12,),generator=rng)
        x=tr[i[:,None]+torch.arange(21)[None,:]]
        sha.update(bytes(x.flatten().tolist()))
        y=x[:,13:]
        q,_=m.score(x[:,:13],y)
        loss=F.cross_entropy(q.flatten(0,1),y.flatten())
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        if (step+1)%60==0: print("base",step+1,float(loss.detach()),file=sys.stderr,flush=True)
    return m.eval().requires_grad_(False),sha.hexdigest()


def base_hash(m):
    d=hashlib.sha256()
    for k,w in m.state_dict().items():
        d.update(k.encode()+b"\0");d.update(bytes(w.contiguous().reshape(-1).view(torch.uint8).tolist()))
    return d.hexdigest()


@torch.no_grad()
def capture(m,rows):
    pieces=[]
    for i in range(0,len(rows),32):
        xx=encode([x[1] for x in rows[i:i+32]])
        s=m.prefill(xx)
        d=m.predict(s)
        h,k,v,b=m.features(s,d)
        prev=torch.cat((s.previous,s.pending),1)[:,-4:]
        assert torch.equal(prev,xx[:,-4:]) and k.shape[1]==62 and s.commits==64
        # No source coordinates or target string enter the feature tuple.
        pieces.append((torch.cat((h,m.embed(prev).flatten(1)),1),k,v,b))
    return tuple(torch.cat(z,0) for z in zip(*pieces))


class Top2(nn.Module):
    def __init__(self,obs,slot,width):
        super().__init__()
        self.query=nn.Sequential(nn.LayerNorm(obs),nn.Linear(obs,2*width),nn.GELU(),nn.Linear(2*width,width))
        self.key=nn.Sequential(nn.LayerNorm(2*slot),nn.Linear(2*slot,2*width),nn.GELU(),nn.Linear(2*width,width))
        self.value=nn.Sequential(nn.LayerNorm(slot),nn.Linear(slot,width))
        self.out=nn.Sequential(nn.Linear(obs+width,2*width),nn.GELU(),nn.Linear(2*width,len(VOCAB)))
        self.gate=nn.Sequential(nn.Linear(obs+1,width),nn.GELU(),nn.Linear(width,1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def route(self,f):
        h,k,v,b=f
        q=self.query(h); kk=self.key(torch.cat((k,v),-1))
        sc=(F.normalize(kk,dim=-1)*F.normalize(q,dim=-1)[:,None]).sum(-1)*8
        g=self.gate(torch.cat((h,sc.amax(1,keepdim=True)),1)).squeeze(1)
        return sc,g

    def fixed(self,f,ix):
        h,k,v,b=f
        return b+self.out(torch.cat((h,self.value(v[torch.arange(len(v)),ix])),1))

    def read(self,f,sc):
        h,k,v,b=f
        w,ix=sc.topk(2,dim=1)
        picked=v.gather(1,ix[:,:,None].expand(-1,-1,v.size(-1)))
        agg=(w.softmax(-1)[:,:,None]*self.value(picked)).sum(1)
        return b+self.out(torch.cat((h,agg),1)),ix

    def forward(self,f):
        sc,g=self.route(f)
        z,ix=self.read(f,sc)
        return torch.where(g[:,None]>=0,z,f[3]),ix,g


class ReaderStream(Wide):
    """Live opt-in v0.8-B; no change to default architecture or accept-time KV."""
    def __init__(self,head):
        super().__init__(2)
        self.extra=head

    def predict(self,s,depth=None):
        d=super().predict(s,depth)
        if s.commits<4:
            return d
        h,k,v,b=self.features(s,d)
        prev=torch.cat((s.previous,s.pending),1)[:,-4:]
        f=(torch.cat((h,self.embed(prev).flatten(1)),1),k,v,b)
        return replace(d,logits=self.extra(f)[0][:,None])


@torch.no_grad()
def verify_live(base,net,rows):
    m=ReaderStream(net).eval()
    for k,state in base.state_dict().items():
        assert k in m.state_dict() and m.state_dict()[k].shape==state.shape
    inc=m.load_state_dict(base.state_dict(),strict=False)
    assert not inc.unexpected_keys and all(k.startswith("extra.") for k in inc.missing_keys)
    x=encode([r[1] for r in rows[:8]])
    feats=capture(base,rows[:8])
    logits,_,gate=net(feats)
    s=m.prefill(x); expected=base.prefill(x)
    assert torch.equal(s.kv.k,expected.kv.k) and torch.equal(s.kv.v,expected.kv.v)
    d=m.predict(s)
    assert torch.equal(logits,d.logits[:,0])
    pred,ls,end,_=m.generate(x,4)
    again,rs=m.score(x,pred)
    assert torch.equal(ls,again) and torch.equal(end.kv.k,rs.kv.k) and torch.equal(end.kv.v,rs.kv.v)
    alt=pred.clone()
    alt[:,1:]=(alt[:,1:]+1)%len(VOCAB)
    z,_=m.score(x,alt)
    assert torch.equal(z[:,:2],ls[:,:2])
    return dict(replay_exact=True,future_causal=True,cache_unchanged=True,active_rows=int((gate>=0).sum()),
                delta=float((logits-feats[3]).abs().max()))


def load_export(path):
    saved=torch.load(path,map_location="cpu",weights_only=True)
    assert saved["format"]=="natural-top2-width-v1" and saved["alphabet"]==VOCAB
    head=Top2(saved["observation"],saved["slot_width"],saved["reader_width"])
    stream=ReaderStream(head).eval().requires_grad_(False)
    stream.load_state_dict(saved["state_dict"],strict=True)
    return stream


def pick(f,ix):
    return tuple(x[ix] for x in f)


def lab(rows):
    return torch.tensor([VOCAB.index(r[2][0]) for r in rows])


def fit(net,fp,fn,pc,nc,seed,steps):
    pos=lab(pc); neg=lab(nc)
    targets=torch.tensor([r[3] for r in pc])
    rnd=torch.Generator().manual_seed(seed+277)
    schedule=hashlib.sha256()
    trace=[]
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    for j in range(steps):
        i=torch.randint(len(pos),(48,),generator=rnd); u=torch.randint(len(neg),(48,),generator=rnd)
        schedule.update(",".join(map(str,i.tolist()+u.tolist())).encode()+b";")
        f=pick(fp,i); n=pick(fn,u)
        sc,g=net.route(f); ns,ng=net.route(n)
        read,_=net.read(f,sc)
        oracle=net.fixed(f,targets[i])
        loss=(F.cross_entropy(read,pos[i])+F.cross_entropy(oracle,pos[i]))/2
        rank=F.cross_entropy(sc,targets[i])
        gate=F.softplus(-g).mean()+F.softplus(ng).mean()
        loss=loss+.35*rank+.5*gate
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True)
        opt.step()
        if (j+1)%100==0 or j+1==steps:
            trace.append([j+1,float(loss.detach()),float(rank.detach()),float(gate.detach())])
    return trace,schedule.hexdigest()


@torch.no_grad()
def check(net,f,rows,keep_items):
    y=lab(rows)
    src=torch.tensor([r[3] for r in rows]);fo=torch.tensor([r[4] for r in rows])
    positive=bool((src>=0).all())
    sc,g=net.route(f)
    live,ix,gt=net(f)
    assert torch.equal(g,gt) and ix.size(1)==2
    parts={"off":f[3],"live":live,"always_top2":net.read(f,sc)[0]}
    if positive: parts.update(source=net.fixed(f,src),foil=net.fixed(f,fo))
    scores={k:dict(nll=F.cross_entropy(v,y,reduction="none").tolist(),acc=(v.argmax(1)==y).tolist()) for k,v in parts.items()}
    compact={k:{field:mean(v) for field,v in one.items()} for k,one in scores.items()}
    found=(ix==src[:,None]).any(1)
    result=dict(rows=len(rows),scores=compact,activated=float((g>=0).float().mean()),
        source_recall=float(found.float().mean()) if positive else None,
        active_source=float((found&(g>=0)).float().mean()) if positive else None,
        live_off=paired(scores["live"]["nll"],scores["off"]["nll"]))
    if positive:
        result["source_foil"]=paired(scores["source"]["nll"],scores["foil"]["nll"])
        result["source_off"]=paired(scores["source"]["nll"],scores["off"]["nll"])
    if keep_items:
        result["per_row"]={k:v["nll"] for k,v in scores.items()}
    return result


def main(a):
    torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    tr,ate=alice(a.alice);_,ote=oz(a.oz)
    if a.base_snapshot and a.base_snapshot.exists():
        saved=torch.load(a.base_snapshot,map_location="cpu",weights_only=True)
        if saved["steps"]!=240: raise ValueError("need full base")
        base=Wide(2).eval().requires_grad_(False)
        base.load_state_dict(saved["state_dict"],strict=True)
        base_schedule=saved["schedule"]
    else:
        base,base_schedule=freeze(tr,steps=2 if a.smoke else 240)
        if a.base_snapshot and not a.smoke:
            torch.save(dict(state_dict=base.state_dict(),schedule=base_schedule,steps=240),a.base_snapshot)
    if not a.smoke:
        archived=Path(__file__).resolve().parents[1]/"results/natural-slot-capacity/width-2-7407.json"
        assert base_schedule==json.loads(archived.read_text())["batch_sha256"]
    chosen=8 if a.smoke else 1024
    test=8 if a.smoke else 256
    fp=book_examples(tr,chosen,173479)
    fn=book_examples(tr,chosen,173467,negative=True)
    aa=book_examples(ate,test,173481,exclude=tr)
    oo=book_examples(ote,test,173483,exclude=tr)
    an=book_examples(ate,test,173485,negative=True,exclude=tr)
    on=book_examples(ote,test,173489,negative=True,exclude=tr)
    lx=examples(a.lambada)
    if a.smoke: lx=lx[:8]
    assert min(map(len,(fp,fn,aa,oo,an,on,lx)))>=8
    if not a.smoke: assert len(fp)>=768 and len(aa)>=96 and len(oo)>=96 and len(lx)==118
    assert not set(r[0] for r in fp)&set(r[0] for r in fn)
    assert not any(r[1]+r[2] in tr for r in (*aa,*oo,*an,*on,*lx))
    joint={"train_pos":fp,"train_neg":fn,"alice":aa,"oz":oo,"alice_no_repeat":an,"oz_no_repeat":on,"lambada":lx}
    features={}
    for k,x in joint.items():
        features[k]=capture(base,x)
        print(k,len(x),file=sys.stderr,flush=True)
    obs,slot=features["train_pos"][0].size(1),features["train_pos"][1].size(-1)
    seeds=(1501,) if a.smoke else (1501,1517,1531)
    result=[]
    for seed in seeds:
        measured={}
        for w in (16,64):
            torch.manual_seed(seed)
            net=Top2(obs,slot,w).eval()
            trace,sampling=fit(net,features["train_pos"],features["train_neg"],fp,fn,seed,2 if a.smoke else 400)
            held={k:check(net,features[k],joint[k],not k.startswith("train")) for k in joint}
            contract=verify_live(base,net,aa)
            if a.export and seed==1501 and not a.smoke:
                m=ReaderStream(net).eval()
                m.load_state_dict(base.state_dict(),strict=False)
                a.export.mkdir(parents=True,exist_ok=True)
                path=a.export/f"natural-top2-{w}-1501.pt"
                torch.save(dict(format="natural-top2-width-v1",alphabet=VOCAB,reader_width=w,
                    observation=obs,slot_width=slot,state_dict=m.state_dict()),path)
                fresh=load_export(path)
                with torch.no_grad():
                    prompts=encode([o[1] for o in aa[:4]])
                    z=m.predict(m.prefill(prompts)).logits
                    assert torch.equal(z,fresh.predict(fresh.prefill(prompts)).logits)
                contract["checkpoint_reload_exact"]=True
                contract["checkpoint_sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
            measured[w]=dict(params=sum(p.numel() for p in net.parameters()),trace=trace,sampling_sha256=sampling,measures=held,contract=contract)
            print(w,seed,held["oz"]["scores"]["live"],file=sys.stderr,flush=True)
        assert measured[16]["sampling_sha256"]==measured[64]["sampling_sha256"]
        result.append(dict(seed=seed,widths=measured))
    meta={k:dict(rows=len(x),target_initials=sorted(set(r[2][0] for r in x)),
          ids=[r[0] for r in x]) for k,x in joint.items()}
    print(json.dumps(dict(base_params=sum(p.numel() for p in base.parameters()),base_initialization=7407,base_batch_sha256=base_schedule,
          base_state_sha256=base_hash(base),sets=meta,torch_version=torch.__version__,smoke=a.smoke,runs=result),indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("alice","oz","lambada"): p.add_argument(k,type=Path)
    p.add_argument("--base-snapshot",type=Path)
    p.add_argument("--export",type=Path)
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())
