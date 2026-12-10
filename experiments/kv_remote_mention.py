"""Preregistered natural remote mention intervention; no targeted training."""
import argparse
from copy import deepcopy
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

import torch

import kv_native_stream_readout as e

NAMES={
    "alice":"alice queen knave judge king hare cook duck hatter turtle rabbit".split(),
    "oz":"dorothy glinda wizard witch toto lion tiger eagle oscar".split(),
}
PREFIX=128
NEAR=40


def word_pattern(term):
    return re.compile(r"(?<![a-z])"+re.escape(term)+r"(?![a-z])")


STOP=set("about above after again against almost along already also although always among another around because before being below between could during either enough every except first found going great having himself herself itself inside instead little might myself never nothing often other others ought outside quite rather really right round shall should since something still there these thing things think those though through together toward under until upon where whether which while whose within without would yourself".split())
WORD=re.compile(r"[a-z]+")


def choose(book,train,held,study):
    freq=Counter(WORD.findall(train))
    words=NAMES[book] if study=="names" else sorted(w for w,n in freq.items() if 5<=len(w)<=10 and n>=8 and w not in STOP)
    chosen=set(words)
    pattern={w:word_pattern(w) for w in words}
    hits=[(i.start(),i[0]) for i in WORD.finditer(held) if i[0] in chosen and freq[i[0]]]; assert hits==sorted(hits)
    choices={}
    for w in words:
        choices.setdefault(len(w),[]).append(w)
    for v in choices.values():
        v.sort(key=lambda q:(-freq[q],q))
    output=[];last=-10000
    for i,w in hits:
        if i<PREFIX or i-last<32:
            continue
        p=held[i-PREFIX:i]
        if p+w in train:
            continue
        matches=list(pattern[w].finditer(p))
        if len(matches)!=1 or PREFIX-matches[0].end()<NEAR:
            continue
        present=set(WORD.findall(p))
        foils=[q for q in choices[len(w)] if q[0]!=w[0] and freq[q] and q not in present]
        if not foils:
            continue
        foil=foils[0]
        left,right=matches[0].span()
        fixed=p[:left]+foil+p[right:]
        assert fixed[-NEAR:]==p[-NEAR:] and len(fixed)==len(p)==PREFIX
        assert not pattern[w].search(fixed) and len(pattern[foil].findall(fixed))==1
        output.append(dict(offset=i,mention_offset=i-PREFIX+left,gap=PREFIX-right,
                           target=w,foil=foil,original=p,edited=fixed))
        last=i
        if len(output)==160:
            break
    return output


@torch.no_grad()
def prefix_states(m, rows):
    chunks=[]
    for x in e.encode(rows).split(48):
        st=m.prefill(x)
        d=m.predict(st)
        chunks.append(m.features(st,d))
    return tuple(torch.cat(a,0) for a in zip(*chunks))


@torch.no_grad()
def logits(head,features,arm):
    h,k,v,b=features
    if arm=="native":
        return b
    return torch.cat([head(h[i],k[i],v[i],b[i],arm)
                      for i in torch.arange(len(b)).split(160)])


def measure(z,cases,exclude_named=False):
    n=len(cases)
    a=torch.tensor([e.VOCAB.index(r["target"][0]) for r in cases])
    b=torch.tensor([e.VOCAB.index(r["foil"][0]) for r in cases])
    rr=torch.arange(n)
    lp=z.double().log_softmax(-1)
    w=lp[rr,a]-lp[rr,b]
    c=lp[rr+n,a]-lp[rr+n,b]
    values=(w-c)*.5
    item=dict(original_log_odds=w.tolist(),edited_log_odds=c.tolist())
    gap=torch.tensor([r["gap"] for r in cases])
    overall={}
    strata=[("all",torch.ones(n,dtype=torch.bool)),("40_79",gap<80),("80_plus",gap>=80)]
    if exclude_named:
        strata.append(("excluding_named_offsets",torch.tensor([not r["in_named_study"] for r in cases])))
    for label,mask in strata:
        if not mask.any():
            overall[label]=dict(n=0)
            continue
        def mean(x):
            return float(x[mask].double().mean())
        overall[label]=dict(n=int(mask.sum()),paired_margin=mean(values),
            both_preferred=mean((w>0)&(c<0)),original_preferred=mean(w>0),
            edit_prefers_foil=mean(c<0),original_first_char_ce=mean(-lp[rr,a]))
    return dict(result=overall,per_pair=item)


def main(a):
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    saved=torch.load(a.base,weights_only=True)
    m=e.StreamingReadout(**saved["config"]).eval()
    m.load_state_dict(saved["state_dict"],strict=True)
    m.requires_grad_(False)
    assert saved["alphabet"]==e.VOCAB
    train,held=(e.alice if a.book=="alice" else e.oz)(a.text)
    cases=choose(a.book,train,held,a.study)
    extra=a.study=="lexical"
    if extra:
        named_offsets={r["offset"] for r in choose(a.book,train,held,"names")}
        for r in cases:
            r["in_named_study"]=r["offset"] in named_offsets
    common={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in
            (("corpus_sha256",a.text),("base_sha256",a.base),("prior_adapter_sha256",a.prior))}
    print(a.book,"qualified pairs:",len(cases),file=sys.stderr,flush=True)
    if not cases:
        print(json.dumps(dict(**common,cases=[],runs=[]),indent=2))
        return
    x=[r["original"] for r in cases]+[r["edited"] for r in cases]
    n=len(cases)
    # Pair each side in identical-size batches, so the zero-change control
    # does not compare different BLAS batch shapes.
    features=tuple(torch.cat((a,b)) for a,b in zip(prefix_states(m,x[:n]),prefix_states(m,x[n:])))
    near=tuple(torch.cat((a,b)) for a,b in zip(prefix_states(m,[p[-NEAR:] for p in x[:n]]),
                                               prefix_states(m,[p[-NEAR:] for p in x[n:]])))
    assert torch.equal(near[-1][:n],near[-1][n:])
    probe=measure(near[-1],cases,extra)
    assert probe["result"]["all"]["paired_margin"]==0 and probe["result"]["all"]["both_preferred"]==0
    train_rows=e.windows(train,e.TRAIN_N,64+e.N_Y,46829)
    print(a.book,"capture original matched fitting split",file=sys.stderr,flush=True)
    fit=e.capture(m,e.encode(train_rows),64)
    runs=[]
    for seed in e.SEEDS:
        torch.manual_seed(seed)
        start=e.new_readout(m,fit).eval()
        e.optimize(start,fit,"dense",100,seed,9134)
        for arm in e.ARMS:
            head=deepcopy(start);e.optimize(head,fit,arm,300,seed,28913)
            zz=logits(head,features,arm)
            res=measure(zz,cases,extra)
            record=dict(arm=arm,seed=seed,**res)
            if seed==e.SEEDS[0] and arm=="top2":
                d=torch.load(a.prior,weights_only=True)
                assert d["base_sha256"]==common["base_sha256"] and d["mode"]=="top2" and d["seed"]==seed
                public=deepcopy(head);public.load_state_dict(d["reader"],strict=True)
                reload=logits(public,features,arm)
                record["prior_logits_max_delta"]=float((zz-reload).abs().max())
                record["prior_weight_max_delta"]=max(float((v-d["reader"][k]).abs().max()) for k,v in head.state_dict().items())
                # Confirm nonempty-prefix evaluation matches the real prediction path.
                m.mode="top2";m.reader=public
                seq=e.encode(x[:2]);live=m.predict(m.prefill(seq)).logits[:,0]
                record["prior_adapter_live_delta"]=float((live-reload[:2]).abs().max())
                assert record["prior_adapter_live_delta"]<3e-5
                m.mode="native";m.reader=None
            runs.append(record)
            print(a.book,seed,arm,res["result"]["all"],file=sys.stderr,flush=True)
    meta=[{k:v for k,v in r.items() if k not in ("original","edited")} for r in cases]
    print(json.dumps(dict(**common,cases=meta,torch_version=torch.__version__,
                          near_only=probe,native=measure(features[-1],cases,extra),runs=runs),indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("book",choices=list(NAMES))
    p.add_argument("text",type=Path)
    p.add_argument("base",type=Path)
    p.add_argument("prior",type=Path)
    p.add_argument("--study",choices=("names","lexical"),default="names")
    main(p.parse_args())
