"""Zero-shot transfer test for the fixed learned Top-2 readers; no fitting."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import string
import sys

import torch
from torch.nn import functional as F

from generate import normal
import kv_targeted_top2 as g
from kv_certified_top2 import CertifiedTop2
from looped_photon_v07_model import slots

PIN="4aa8d02cd17c719165fc8a7887fddd641f43fcafa4b1c806ca8abc31fabdb226"


def lambada(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==PIN
    dataset=[]
    for i,row in enumerate(path.read_text(encoding="utf-8").splitlines()):
        s=json.loads(row)["text"].rstrip(string.whitespace+string.punctuation+"’”»…")
        m=re.search(r"(?<![A-Za-z'’\-])([A-Za-z]{2,12})$",s)
        if m is None:
            continue
        word=m[1].lower()
        prefix=normal(s[:m.start()],g.base.VOCAB)
        if len(prefix)<256:
            continue
        pattern=re.compile(r"(?<![a-z])"+word+r"(?![a-z])")
        if not pattern.search(prefix[-256:]) or pattern.search(prefix[-40:]):
            continue
        dataset.append((i,prefix[-256:],word))
    subset=random.Random(100817).sample(dataset,min(128,len(dataset)))
    return subset,len(dataset)


@torch.no_grad()
def inspect(m,head,state):
    assert m.targeted is None
    d=m.predict(state)
    b=d.logits[:,0]
    if slots(state)<4:
        return d,b,b.new_zeros(len(b)),torch.empty((len(b),0),dtype=torch.long)
    z,chosen,gate=head(m.features(state,d))
    return d,z,gate,chosen


@torch.no_grad()
def question(m,head,text,book):
    train,held=(g.base.alice if book=="alice" else g.base.oz)(text)
    allrows=g.corpus_rows(held,128,128,91461,exclude=train)
    out={}
    fmt={"which":" which letter was stored under key {key}? ",
         "tell":" tell me the value for entry {key}. "}
    take=torch.cat((torch.arange(64),torch.arange(128,192)))
    for phase,num in g.PHASES.items():
        x,q,src,y=g.examples(allrows,num,290147,True)
        x=x[take];q=q[take];src=src[take];y=g.VAL[y[take]]
        pref=x[:,:124]; out[phase]={}
        for name in ("symbolic",*fmt):
            suffix=x[:,124:] if name=="symbolic" else g.base.encode([fmt[name].format(key=g.base.VOCAB[d]) for d in q])
            # No target character is included in either prefix.
            z=torch.cat((pref,suffix),1)
            outputs=[];base=[];gates=[];ranks=[]
            for b in z.split(32):
                s=m.prefill(b)
                d,l,gate,rk=inspect(m,head,s)
                outputs.append(l);base.append(d.logits[:,0]);gates.append(gate);ranks.append(rk)
            l,b,gate,rk=(torch.cat(xx,0) for xx in (outputs,base,gates,ranks))
            hit=l.argmax(-1)==y
            hit0=b.argmax(-1)==y
            frac=lambda v:float(v.float().mean())
            out[phase][name]=dict(pairs=64,rate=frac(hit),paired=frac(hit[:64]&hit[64:]),
                    base_paired=frac(hit0[:64]&hit0[64:]),activation=frac(gate>0),
                    active_source_hit=frac((gate>0)&(rk==src[:,None]).any(1)),
                    delta=float((l-b).abs().max()),
                    gold_nll=float(F.cross_entropy(l,y)),base_nll=float(F.cross_entropy(b,y)))
    return out


@torch.no_grad()
def natural(m,head,subset,count):
    out={}
    for ctx in (256,40):
        measure={k:[] for k in ("gold_num","base_nll","reader_nll","base_first","reader_first",
                                "base_exact","reader_exact","gate_start","gate_any",
                                "max_delta","changed_steps")}
        # Score each real target; padding is only used after that target ends and excluded.
        for chunk_start in range(0,len(subset),32):
            chunk=subset[chunk_start:chunk_start+32]
            x=g.base.encode([p[-ctx:] for _,p,_ in chunk])
            ln=torch.tensor([len(w) for _,_,w in chunk])
            width=int(ln.max())
            yy=g.base.encode([w.ljust(width) for _,_,w in chunk])
            s=m.prefill(x)
            initial=s
            seen=[];deltas=[];nll=[];nll2=[];p1=[];p2=[]
            for j in range(width):
                d,on,gate,_=inspect(m,head,s)
                b=d.logits[:,0]
                mask=j<ln
                seen.append((gate>0)&mask)
                deltas.append((on-b).abs().amax(1)*mask)
                nll.append(F.cross_entropy(b,yy[:,j],reduction="none")*mask)
                nll2.append(F.cross_entropy(on,yy[:,j],reduction="none")*mask)
                p1.append(b.argmax(1));p2.append(on.argmax(1))
                s=m.accept(s,d,yy[:,j:j+1])
            # Independently greedy continuation: no gold character goes into this rollout.
            exact=[]
            for mode in (False,True):
                s=initial
                sols=[]
                for j in range(width):
                    m.targeted=head if mode else None
                    d=m.predict(s)
                    t=d.logits[:,0].argmax(1,keepdim=True)
                    sols.append(t)
                    s=m.accept(s,d,t)
                ans=torch.cat(sols,1)
                exact.append(((ans==yy)|(torch.arange(width)[None,:]>=ln[:,None])).all(1))
                m.targeted=None
            vals={"gold_num":ln,"base_nll":torch.stack(nll,1).sum(1),
                  "reader_nll":torch.stack(nll2,1).sum(1),"base_first":p1[0]==yy[:,0],"reader_first":p2[0]==yy[:,0],
                  "base_exact":exact[0],"reader_exact":exact[1],"gate_start":seen[0],"gate_any":torch.stack(seen,1).any(1),
                  "max_delta":torch.stack(deltas,1).amax(1),"changed_steps":(torch.stack(deltas,1)>0).sum(1)}
            for k,v in vals.items():
                measure[k].extend(v.tolist())
        n=len(subset);assert n
        chars=sum(measure["gold_num"])
        td={k:sum(measure[k])/n for k in ("base_first","reader_first","base_exact","reader_exact","gate_start","gate_any")}
        td.update(target_chars=chars,passages=n,max_logit_delta=max(measure["max_delta"]),
                  base_ce=sum(measure["base_nll"])/chars,reader_ce=sum(measure["reader_nll"])/chars,
                  changed_steps=sum(measure["changed_steps"]))
        out[ctx]=td
        print("LAMBADA capacity",ctx,td,file=sys.stderr,flush=True)
    return dict(eligible=count,source_indices=[i for i,_,_ in subset],scores=out)


def main(a):
    torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    ck=torch.load(a.base,weights_only=True,map_location="cpu")
    saved=torch.load(a.reader,weights_only=True,map_location="cpu")
    assert saved["base_sha256"]==g.weight_sha(a.base) and saved["mode"]=="certified-top2-v2"
    m=g.TargetedBridge(**ck["config"]).eval().requires_grad_(False)
    m.load_state_dict(ck["state_dict"],strict=True)
    head=CertifiedTop2(saved["hidden"],saved["width"],saved["observation"]).eval().requires_grad_(False)
    head.load_state_dict(saved["state_dict"],strict=True)
    language,count=lambada(a.lambada)
    q=question(m,head,a.text,a.book)
    print(a.book,"question evaluation done",file=sys.stderr,flush=True)
    natural_text=natural(m,head,language,count)
    print(json.dumps(dict(book=a.book,base_sha256=g.weight_sha(a.base),reader_sha256=g.weight_sha(a.reader),
                 dataset_sha256=PIN,questions=q,lambada=natural_text),indent=2,allow_nan=False))


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("book",choices=("alice","oz"))
    for k in ("text","base","reader","lambada"):
        a.add_argument(k,type=Path)
    main(a.parse_args())
