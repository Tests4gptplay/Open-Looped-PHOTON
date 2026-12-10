"""Paired cue-only anchor switches over held book text, no new learned weights."""
import argparse, hashlib, json, random
from pathlib import Path
from statistics import mean
import sys
import torch

from kv_natural_prefix_address import CTX, IDS, LET, model, ids
from kv_natural_prefix_optin import open_read
from kv_native_stream_readout import alice, oz
from kv_prefix_anchor import step, links, possible

FORMS=(" after {} spell: {}", " following {} complete: {}", " look after {}: {}")
NAMES=("after_spell","following_complete","look_after")
HEAD_SHA="ad30d8b84dc4bc0512cbf659dd7c752f3dc53381547a2d8dd2f2e8b736d4b9c3"

def mine(text,fn,n,seed,cue_len,history_exclude=None):
    rng=random.Random(seed)
    ends=list(range(CTX,len(text),7));rng.shuffle(ends)
    seen=set();out=[]
    for end in ends:
        xx=text[end-CTX:end]; grp={}
        for a,w,l,r in links(xx):
            if 2<=len(a)<=10 and cue_len<len(w)<=8 and l>=20 and r<=CTX-32:
                grp.setdefault((len(a),w[:cue_len]),[]).append((a,w))
        groups=list(grp.items());rng.shuffle(groups)
        found=False
        for (_,q),items in groups:
            if len(items)<2:continue
            rng.shuffle(items)
            for aa,wa in items:
                for ab,wb in items:
                    if aa==ab or wa[cue_len]==wb[cue_len]:continue
                    sa=fn.format(aa,q);sb=fn.format(ab,q)
                    if len(sa)!=len(sb):raise AssertionError("matched cue geometry")
                    h=text[end-(CTX-len(sa)):end]
                    if h in seen or (history_exclude and h in history_exclude):continue
                    ca,cb=(possible(h,a,q) for a in (aa,ab))
                    if {c[0] for c in ca}!={wa} or {c[0] for c in cb}!={wb}:continue
                    aa0=max(ca,key=lambda z:z[1]);bb0=max(cb,key=lambda z:z[1])
                    ix1,off1=divmod(aa0[1],4);ix2,off2=divmod(bb0[1],4)
                    if min(aa0[1],bb0[1])<8 or max(aa0[2],bb0[2])>CTX-32:continue
                    if off1+len(wa)>8 or off2+len(wb)>8 or abs(ix1-ix2)<2:continue
                    # Same observed corpus, equal-length anchor, only anchor text can change.
                    xa=h+sa; xb=h+sb
                    if sum(u!=v for u,v in zip(xa,xb,strict=True))==0: raise AssertionError
                    cc=fn.format(aa+" or "+ab,q)
                    hc=text[end-(CTX-len(cc)):end]
                    if not possible(hc,aa,q) or not possible(hc,ab,q):continue
                    other=sorted({a for a,_,_,_ in links(h) if len(a)==len(aa) and a!=aa and a!=ab and not possible(h,a,q)})
                    if not other:continue
                    xm=h+fn.format(rng.choice(other),q)
                    xno=(h+(" "*(len(sa)-len(q)))+q)
                    assert all(len(x)==CTX for x in (xa,xb,hc+cc,xm,xno))
                    out.append(dict(pair_id=end,form=fn,source=[(ix1,off1),(ix2,off2)],suffix=[wa[cue_len:],wb[cue_len:]],
                        cue=q,anchors=[aa,ab],good=[xa,xb],negative=[hc+cc,xm,xno]))
                    seen.add(h);found=True;break
                if found:break
            if found:break
        if len(out)==n:break
    return out

def pmean(x):return float(x.float().mean())

@torch.no_grad()
def run(m,r,examples):
    positives=[x for row in examples for x in row["good"]]
    source=[z for row in examples for z in row["source"]]
    foil=[source[i^1] for i in range(len(source))]
    labels=ids([t for row in examples for t in row["suffix"]])
    negatives=[x for row in examples for x in row["negative"]]
    observed=[]; bad=[]
    for i in range(0,len(positives),32):
        observed.append(step(m,r,positives[i:i+32],foil[i:i+32]))
    for i in range(0,len(negatives),32):
        bad.append(step(m,r,negatives[i:i+32]))
    selected=[s for obs in observed for s in obs["selected"]]
    hit=torch.tensor([z is not None and tuple(z[:2])==tuple(w) for (z,_),w in zip(selected,source,strict=True)])
    batch=lambda k:torch.cat([x[k] for x in observed])
    check=lambda z:((z.argmax(-1)==labels)|(labels==-100)).all(1)
    good=check(batch("word"));wrong=check(batch("foil"));zero=check(batch("zero"))
    chosen=IDS[labels[:,0]];rr=torch.arange(len(chosen))
    old=-batch("base")[rr,chosen].clamp_min(1e-20).log()
    pred=-batch("mix")[rr,chosen].clamp_min(1e-20).log()
    negs=[y for b in bad for y in b["selected"]]
    neg_active=torch.cat([b["active"] for b in bad])
    same=torch.cat([(b["mix"]==b["base"]).all(1) for b in bad])
    assert not neg_active.any() and bool(same.all())
    assert [x[1] for x in negs]==["conflict","missing","no_request"]*len(examples)
    both=lambda s:pmean(s.reshape(-1,2).all(1))
    full_switch=good.reshape(-1,2).all(1)
    assert bool((~full_switch | (batch("word").argmax(2)[0::2,0]!=batch("word").argmax(2)[1::2,0])).all())
    return dict(pairs=len(examples),address=pmean(hit),address_pair=both(hit),
      exact=pmean(good),exact_pair=both(good),other_pair=both(wrong),zero_pair=both(zero),
      nll_gain=float((old-pred).mean()),worst_harm=float((pred-old).max()),
      negative_rows=len(negs),negative_unchanged=pmean(same),
      ids=[row["pair_id"] for row in examples],
      gain_rows=(old-pred).tolist(),hit_rows=hit.tolist(),exact_rows=good.tolist(),
      alternate_exact_rows=wrong.tolist(),zero_exact_rows=zero.tolist())

def main(a):
    torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    train,held=alice(a.alice);_,other=oz(a.oz)
    ds={}
    for b,t in (("alice",held),("oz",other)):
        for i,fn in enumerate(FORMS):
            n=8 if a.smoke else 42
            rows=mine(t,fn,n,627211+13*i,2 if i!=1 else 3,history_exclude=train)
            assert len(rows)>=min(24,n),(b,NAMES[i],len(rows),n)
            ds[b,NAMES[i]]=rows
    if a.counts:
        print(json.dumps({b+"/"+k:len(v) for (b,k),v in ds.items()}));return
    base=model(a)
    digest=hashlib.sha256(a.head.read_bytes()).hexdigest()
    assert digest==HEAD_SHA
    rr,q=open_read(a.head);assert q["seed"]==1501
    result={}
    for (b,k),ex in ds.items():
        result[b+"/"+k]=run(base,rr,ex)
        print(b,k,result[b+"/"+k]["nll_gain"],file=sys.stderr,flush=True)
    print(json.dumps(dict(head_sha=digest,base_sha=hashlib.sha256(a.base.read_bytes()).hexdigest(),
                    torch=torch.__version__,smoke=a.smoke,panels=result),indent=2,allow_nan=False))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("alice","oz","base","head"):p.add_argument(k,type=Path)
    p.add_argument("--counts",action="store_true");p.add_argument("--smoke",action="store_true")
    main(p.parse_args())
