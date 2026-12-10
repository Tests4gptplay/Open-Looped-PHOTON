"""Forced natural lexical-evidence slot vs adjacent foil, with no gold continuation fed."""
import argparse
import json
from pathlib import Path
import random
import re
from statistics import mean

import torch
from torch.nn import functional as F

import kv_native_stream_readout as native
from kv_certified_top2 import CertifiedTop2
from kv_targeted_top2 import TargetedBridge, weight_sha
from kv_top2_transfer import lambada

MODES=("off","live","source","foil")


def examples(path):
    subset,_=lambada(path)
    out=[]
    for i,x,word in subset:
        found=list(re.finditer(r"(?<![a-z])"+word+r"(?![a-z])",x[:-40]))
        # Find an actual match valid against the whole observed prefix, not a cutoff artifact.
        found=[u for u in found if u.end()<len(x) and not x[u.end()].isalpha()]
        if not found:
            continue
        match=found[-1]; pos=match.start()
        if pos<16:
            continue
        gold=pos//4
        first_char=pos%4
        occupied={s for m in re.finditer(r"(?<![a-z])"+word+r"(?![a-z])",x)
                  for s in range(m.start()//4,(m.end()-1)//4+1)}
        def is_foil(s):
            return 4<=s<54 and s not in occupied and re.fullmatch("[a-z]",x[4*s+first_char]) and x[4*s+first_char]!=word[0]
        # Fixed order alternates adjacent earlier/later slots.
        foil=next((s for step in range(1,5) for s in (gold-step,gold+step) if is_foil(s)),None)
        if foil is not None:
            assert x[pos:pos+len(word)]==word and len(x)==256
            out.append((i,x,word,gold,foil,first_char))
    return out


def paired(a,b):
    delta=[b0-a0 for a0,b0 in zip(a,b,strict=True)]
    rng=random.Random(66071)
    sims=sorted(mean(rng.choices(delta,k=len(delta))) for _ in range(4000))
    return dict(gain_nats=mean(delta),ci95=[sims[100],sims[3899]])


@torch.no_grad()
def run(m,head,rows,is_cert):
    def decode(s,mode,source,foil):
        d=m.predict(s); b=d.logits[:,0]
        if mode=="off":
            return d,b
        f=m.features(s,d)
        if mode=="live":
            return d,head(f)[0] if is_cert else head(*f,"top2")
        h,_,v,b=f[:4]
        ix=source if mode=="source" else foil
        assert int(ix.max())<v.shape[1]
        values=head.v(v[torch.arange(len(h)),ix])
        lr=head.logit(h,values,b) if is_cert else b+head.out(torch.cat((h,values),1))
        return d,lr

    items=[]
    for start in range(0,len(rows),32):
        batch=rows[start:start+32]
        x=native.encode([r[1] for r in batch])
        source=torch.tensor([r[3] for r in batch]); foil=torch.tensor([r[4] for r in batch])
        leng=torch.tensor([len(r[2]) for r in batch])
        good=native.encode([r[2].ljust(int(leng.max())) for r in batch])
        init=m.prefill(x)
        assert init.commits==64
        payloads=m.features(init,m.predict(init))[2]
        assert (payloads[torch.arange(len(batch)),source]!=payloads[torch.arange(len(batch)),foil]).any(1).all()
        aggregate={}
        for mode in MODES:
            # Use only self-generated characters, not the answer, for all subsequent decisions.
            s=init; out=[]; score=None
            for step in range(good.shape[1]):
                d,z=decode(s,mode,source,foil)
                if step==0:
                    score=F.cross_entropy(z,good[:,0],reduction="none").tolist()
                chosen=z.argmax(1,keepdim=True)
                out.append(chosen)
                s=m.accept(s,d,chosen)
            produced=torch.cat(out,1)
            eq=produced==good
            exact=(eq|(torch.arange(good.shape[1])[None,:]>=leng[:,None])).all(1)
            aggregate[mode]=(score,eq[:,0].tolist(),exact.tolist())
        for z,r in enumerate(batch):
            items.append(dict(id=r[0],target_is_az=r[2][0] in "az",source=r[3],foil=r[4],offset=r[5],
                              modes={k:dict(nll=v[0][z],first=v[1][z],exact=v[2][z]) for k,v in aggregate.items()}))
    methods={k:{s:mean(r["modes"][k][s] for r in items) for s in ("nll","first","exact")} for k in MODES}
    comps={k:paired([r["modes"]["source"]["nll"] for r in items],[r["modes"][k]["nll"] for r in items])
           for k in ("off","foil")}
    return dict(scores=methods,paired=comps,source_wins=all(v["gain_nats"]>=.02 and v["ci95"][0]>0 for v in comps.values()),items=items)


def main(a):
    torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    ck=torch.load(a.base,map_location="cpu",weights_only=True)
    cert=torch.load(a.cert,map_location="cpu",weights_only=True)
    old=torch.load(a.native,map_location="cpu",weights_only=True)
    sha=weight_sha(a.base)
    assert cert["base_sha256"]==old["base_sha256"]==sha and ck["arm"]=="B" and ck["alphabet"]==native.VOCAB
    rows=examples(a.lambada)
    assert len(rows)>=96
    tr,_=(native.alice if a.book=="alice" else native.oz)(a.text)
    assert not any(x+word in tr for _,x,word,*_ in rows)
    if a.smoke: rows=rows[:8]
    m=TargetedBridge(**ck["config"]).eval();m.load_state_dict(ck["state_dict"],strict=True)
    h=CertifiedTop2(cert["hidden"],cert["width"],cert["observation"]).eval()
    h.load_state_dict(cert["state_dict"],strict=True)
    x=run(m,h,rows,True)
    m=native.StreamingReadout(**ck["config"]).eval();m.load_state_dict(ck["state_dict"],strict=True)
    h=native.Readout(m.core.d0,m.core.d2).eval();h.load_state_dict(old["reader"],strict=True)
    y=run(m,h,rows,False)
    print(json.dumps(dict(book=a.book,count=len(rows),base_sha=sha,cert_sha=weight_sha(a.cert),native_sha=weight_sha(a.native),
                     certified_blend=x,prose_native=y,smoke=a.smoke),indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("book",choices=("alice","oz"))
    for k in ("text","base","cert","native","lambada"): p.add_argument(k,type=Path)
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())
