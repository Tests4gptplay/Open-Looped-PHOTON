"""Train an optional wider intent head, then isolate adaptation of the value/logit reader."""
import argparse
import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

import kv_targeted_top2 as p
from kv_certified_top2 import CertifiedTop2, key_class
from kv_top2_transfer import lambada, natural
from looped_photon_v07_model import Stream

FIT = (
    " ?{key}?", " which letter was stored under key {key}? ",
    " tell me the value for entry {key}. ", " for key {key}, give the letter. ",
    " what is the value at {key}? ", " retrieve entry {key} for me. ",
)
HELD = (
    " what letter belongs to entry {key}? ", " give me the letter for number {key}. ",
    " for entry {key}, what was recorded? ", " at key {key}, name its value. ",
)
NEG_FIT = (" i wrote key {key} on this page. ", " entry {key} is on the list. ",
           " who mentioned entry {key} earlier? ", " if key {key} is missing, stop. ")
NEG_HELD = (" entry {key} was on the shelf. ", " why is key {key} so important? ")
WINDOW = 48


class Reader(CertifiedTop2):
    def __init__(self, saved):
        super().__init__(saved["hidden"], saved["width"], saved["observation"])
        self.load_state_dict(saved["state_dict"], strict=True)
        d=saved["observation"]//4
        self.language=nn.Sequential(nn.Conv1d(d,48,5,padding=2),nn.GELU(),
                                    nn.Conv1d(48,48,5,padding=2),nn.GELU())
        self.query=nn.Sequential(nn.Linear(96+saved["hidden"],64),nn.GELU(),nn.Linear(64,5))
        self.wide=True

    def components(self,h,k,v,b,obs):
        short=obs[:,-(self.intent[0].in_features-h.shape[1]):]
        score,old,tag=super().components(h,k,v,b,short)
        if not self.wide:
            return score,old,tag
        z=self.language(obs.reshape(len(obs),WINDOW,-1).transpose(1,2))
        return score,self.query(torch.cat((h,z.amax(2),z[:,:,-4:].mean(2)),1)),tag


@dataclass(frozen=True)
class RecentStream(Stream):
    recent: torch.Tensor | None = None


class Bridge(p.TargetedBridge):
    def prefill(self,prompt):
        s=super().prefill(prompt[:,:0])
        s=RecentStream(s.kv,s.top,s.fine,s.previous,s.pending,s.commits,prompt[:,:0])
        for token in prompt.split(1,1) if prompt.shape[1] else ():
            s=self.accept(s,self.predict(s),token)
        return s

    def accept(self,s,decision,token):
        t=super().accept(s,decision,token)
        recent=torch.cat((s.recent,token),dim=1)[:,-WINDOW:].contiguous().clone()
        return RecentStream(t.kv,t.top,t.fine,t.previous,t.pending,t.commits,recent)

    def features(self,s,d):
        h,k,v,b,_=super().features(s,d)
        recent=s.recent
        # Padding is only for the neural observation; it is not added to the model stream.
        obs=self.embed(recent)
        obs=F.pad(obs,(0,0,WINDOW-obs.size(1),0)).flatten(1)
        return h,k,v,b,obs


@torch.no_grad()
def capture(m,x,forms=None,key=None,ans=None,cache=None):
    out=[];after=[]
    for i in torch.arange(len(x)).split(64):
        z=x[i] if forms is None else p.base.encode([
            forms.format(key=p.base.VOCAB[j]) for j in key[i]])
        start=int(i[0])
        if forms is None:
            s=m.prefill(z)
        else:
            assert cache is not None
            if start not in cache:
                cache[start]=m.prefill(x[i,:124])
            s=cache[start]
            for j in z.split(1,1):
                s=m.accept(s,m.predict(s),j)
        decision=m.predict(s)
        out.append(m.features(s,decision))
        if ans is not None:
            q=m.accept(s,decision,ans[i,None])
            after.append(m.features(q,m.predict(q)))
    return p.cat(out),p.cat(after) if after else None


def data(m,train,held,smoke):
    tr=p.corpus_rows(train,12 if smoke else 128,128,985757)
    te=p.corpus_rows(held,8 if smoke else 64,128,990151,exclude=train)
    assert not set(tr)&set(te)
    pt=p.base.encode(p.base.windows(train,12 if smoke else 192,129,993173))
    pe=p.base.encode(p.base.windows(held,8 if smoke else 256,129,995183,exclude=train))
    pn=capture(m,pt[:,:128])[0]; real=capture(m,pe[:,:128])[0]
    yes=[];missing=[];neg=[pn];tests={};guards={}
    for phase,pos in p.PHASES.items():
        x,key,src,y=p.examples(tr,pos,997147,False)
        xx,kk,ss,yy=p.examples(te,pos,999331,True)
        tr_cache, test_cache, first_test_cache = {}, {}, {}
        rc=torch.arange(len(x))
        tags=key_class(x[:,:124].reshape(len(x),31,4)[:,:,2 if pos==0 else 1])
        absent=~(tags[:,:,None]==torch.arange(1,5)).any(1)
        which=((torch.arange(4)[None,:]+rc[:,None])%4).masked_fill(~absent,-1).argmax(1)
        assert absent[rc,which].all()
        absent_key=p.KEYS[which]
        for i,q in enumerate(FIT):
            if i==0:
                f,a=capture(m,x,ans=p.VAL[y])
            else:
                f,a=capture(m,x,q,key,ans=p.VAL[y],cache=tr_cache)
            yes.append((f,src,p.VAL[y],key_class(key)))
            neg.append(a)
            nf,_=capture(m,x,q,absent_key,cache=tr_cache)
            missing.append((nf,key_class(absent_key)))
        for q in NEG_FIT:
            neg.append(capture(m,x,q,key,cache=tr_cache)[0])
        tests[phase]={}
        for i,q in enumerate((*HELD,FIT[0],*FIT[1:3])):
            f,a=capture(m,xx,q,kk,ans=p.VAL[yy],cache=test_cache)
            tests[phase][str(i)]=(f,a,ss,p.VAL[yy],key_class(kk))
        nn=len(te)
        orig=xx[:nn].reshape(nn,32,4); dec=xx[2*nn:].reshape(nn,32,4)
        edit=(orig!=dec).any(2)
        assert (edit.sum(1)==1).all()
        ttag=key_class(xx[:nn,:124].reshape(nn,31,4)[:,:,2 if pos==0 else 1])
        choose=(~(ttag[:,:,None]==torch.arange(1,5)).any(1)).long().argmax(1)
        guards[phase]={"decoy":edit.long().argmax(1),
            "absent":[capture(m,xx[:nn],q,p.KEYS[choose],cache=first_test_cache)[0] for q in HELD],
            "non_retrieval":[capture(m,xx[:nn],q,kk[:nn],cache=first_test_cache)[0] for q in NEG_HELD]}
        print(phase,"features captured",file=sys.stderr,flush=True)
    return yes,missing,neg,tests,guards,real,pe[:,128]


def batch(n,count,rng):
    return torch.randint(n,(count,),generator=rng)


def intent(net,yes,miss,neg,seed,steps):
    net.requires_grad_(False)
    for mod in (net.language,net.query):
        mod.requires_grad_(True)
    opt=torch.optim.AdamW([a for a in net.parameters() if a.requires_grad],lr=.0025)
    rng=torch.Generator().manual_seed(seed+1103)
    extras=torch.Generator().manual_seed(seed+1109)
    trace=[]
    for j in range(steps):
        pos=choose(yes,rng); remote=choose(miss,extras); no=choose(neg,extras)
        i=batch(len(pos[2]),64,rng); k=batch(len(remote[1]),32,extras); n=batch(len(no[0]),64,extras)
        _,qi,_=net.components(*p.idx(pos[0],i))
        _,qm,_=net.components(*p.idx(remote[0],k))
        _,qn,_=net.components(*p.idx(no,n))
        loss=F.cross_entropy(qi,pos[3][i])+.5*F.cross_entropy(qm,remote[1][k])+F.cross_entropy(qn,torch.zeros(len(n),dtype=torch.long))
        update(net,opt,loss)
        if (j+1)%100==0 or j+1==steps: trace.append(float(loss.detach()))
    return trace


def choose(groups,rng):
    return groups[int(torch.randint(len(groups),(1,),generator=rng))]


def update(net,opt,loss):
    assert torch.isfinite(loss)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),4.,error_if_nonfinite=True)
    opt.step()


def values(net,yes,seed,steps):
    net.requires_grad_(False); net.v.requires_grad_(True); net.out.requires_grad_(True)
    opt=torch.optim.AdamW([a for a in net.parameters() if a.requires_grad],lr=.0015)
    rng=torch.Generator().manual_seed(seed+1103)
    trace=[]
    for j in range(steps):
        pos=choose(yes,rng)
        i=batch(len(pos[2]),64,rng)
        f=p.idx(pos[0],i)
        h,_,v,b,_=f
        logits=net.logit(h,net.v(v[torch.arange(len(i)),pos[1][i]]),b)
        z,_,gate=net(f);active=gate>0
        loss=F.cross_entropy(logits,pos[2][i])
        if active.any(): loss=.5*loss+.5*F.cross_entropy(z[active],pos[2][i][active])
        update(net,opt,loss)
        if (j+1)%100==0 or j+1==steps: trace.append(float(loss.detach()))
    return trace


def frac(a):
    return float(a.float().mean())


@torch.no_grad()
def scores(net,row,dec):
    f,post,src,y,q=row
    h,k,v,b,obs=f
    z,ids,gate=net(f)
    sc,qi,tag=net.components(*f)
    n=len(y)//3; rr=torch.arange(n)
    win=z.argmax(1)==y
    def pair(hit): return frac(hit[:n]&hit[n:2*n])
    def swap(which,start):
        nk,nv=k[:n].clone(),v[:n].clone()
        nk[rr,which],nv[rr,which]=k[start+rr,which],v[start+rr,which]
        return net((h[:n],nk,nv,b[:n],obs[:n]))[0].argmax(1)
    changed=swap(src[:n],n)
    same=swap(dec,2*n)
    oracle=net.logit(h,net.v(v[torch.arange(len(y)),src]),b)
    allow=tag.argmax(-1)==q[:,None]
    val=allow.any(1)
    forced=b.clone()
    if val.any():
        w,i=sc[val].masked_fill(~allow[val],-torch.inf).topk(2,1)
        vv=v[val].gather(1,i[:,:,None].expand(-1,-1,v.shape[-1]))
        forced[val]=net.logit(h[val],(w.softmax(1)[:,:,None]*net.v(vv)).sum(1),b[val])
    matched=(ids==src[:,None]).any(1)&(gate>0)
    return dict(pairs=n,paired=pair(win),base_paired=pair(b.argmax(1)==y),accuracy=frac(win),
                key_accuracy=frac(qi.argmax(1)==q),source_tag=frac(tag.argmax(-1)[torch.arange(len(y)),src]==q),
                active=frac(gate>0),source_hit=frac(matched),
                source_only_swap=frac(win[:n]&(changed==y[n:2*n])),
                decoy_swap_held=frac(win[:n]&(same==y[:n])),
                post_active=frac(net(post)[2]>0),forced_query_pair=pair(forced.argmax(1)==y),
                forced_slot_pair=pair(oracle.argmax(1)==y),
                by_key={str(i):dict(pairs=int((q[:n]==i).sum()),correct=int(((q[:n]==i)&win[:n]&win[n:2*n]).sum()))
                        for i in range(1,5)})


@torch.no_grad()
def report(net, tests, guards, real, y):
    by={}
    for name,rows in tests.items():
        by[name]={k:scores(net,row,guards[name]["decoy"]) for k,row in rows.items()}
        for neg in ("absent","non_retrieval"):
            by[name][neg]=[frac(net(f)[2]>0) for f in guards[name][neg]]
    return dict(phases=by,plain=p.ordinary(net,real,y))


def main(a):
    torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    ck=torch.load(a.base,weights_only=True,map_location="cpu")
    prior=torch.load(a.reader,weights_only=True,map_location="cpu")
    sha=p.weight_sha(a.base)
    assert prior["mode"]=="certified-top2-v2" and prior["base_sha256"]==sha and ck["arm"]=="B"
    m=Bridge(**ck["config"]).eval().requires_grad_(False)
    m.load_state_dict(ck["state_dict"],strict=True)
    tr,te=(p.base.alice if a.book=="alice" else p.base.oz)(a.text)
    yes,miss,neg,tests,guards,real,y=data(m,tr,te,a.smoke)
    subset,n=lambada(a.lambada)
    runs=[]
    for seed in (1501,) if a.smoke else (1501,1517,1531):
        torch.manual_seed(seed); net=Reader(prior).eval()
        net.wide=False
        if not runs:
            before=report(net,tests,guards,real,y)
        net.wide=True
        i=intent(net,yes,miss,neg,seed,2 if a.smoke else 400)
        recognized=report(net,tests,guards,real,y)
        tuned=copy.deepcopy(net)
        v=values(tuned,yes,seed,2 if a.smoke else 400)
        jointly=report(tuned,tests,guards,real,y)
        for phase, rs in recognized["phases"].items():
            for key, row in rs.items():
                if isinstance(row,dict):
                    for k in ("key_accuracy","source_hit","active"):
                        assert row[k]==jointly["phases"][phase][key][k]
        contract={}
        for name, head in (("intent",net),("joint",tuned)):
            # Integration check using a held suffix; no reference labels enter predict.
            x,k,_,_=p.examples(p.corpus_rows(te,4,128,990151,exclude=tr),3,999331,False)
            suffix=p.base.encode([HELD[0].format(key=p.base.VOCAB[j]) for j in k])
            contract[name]=p.contract(m,head,torch.cat((x[:,:124],suffix),1))
        runs.append(dict(seed=seed,intent_trace=i,value_trace=v,intent=recognized,joint=jointly,contract=contract))
        print(a.book,seed,"done",file=sys.stderr,flush=True)
        if seed==1501 and not a.smoke:
            # Never used for fitting or checkpoint selection, not a published LAMBADA score.
            language=natural(m,tuned,subset,n)
    print(json.dumps(dict(book=a.book,base_sha256=sha,reader_sha256=p.weight_sha(a.reader),
                     code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                     fit_rows=sum(len(r[2]) for r in yes),fit_templates=FIT,held_templates=HELD,frozen=before,
                     natural=language if not a.smoke else None,runs=runs,smoke=a.smoke),indent=2,allow_nan=False))


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("book",choices=("alice","oz"))
    for k in ("text","base","reader","lambada"):
        a.add_argument(k,type=Path)
    a.add_argument("--smoke",action="store_true")
    main(a.parse_args())
