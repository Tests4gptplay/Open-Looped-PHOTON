"""An opt-in explicit anchor for two same-prefix natural-history candidates."""
import argparse, json, re
from pathlib import Path
from statistics import mean

import torch
from torch.nn import functional as F
from generate import normal
from kv_native_stream_readout import VOCAB, encode
from kv_natural_prefix_address import CTX, LET, IDS, model
from kv_natural_prefix_optin import open_read

ALPHA=.009
WORDS=re.compile(r"[a-z]+")
QUERY=re.compile(r"\s(?:(?:look )?after|following)\s+(?P<a>[a-z]{2,12})(?:\s+or\s+(?P<b>[a-z]{2,12}))?(?:\s+(?:spell|complete))?\s*:\s*(?P<q>[a-z]{2,3})$")

def links(text):
    words=list(WORDS.finditer(text))
    return [(l[0],r[0],r.start(),r.end()) for l,r in zip(words,words[1:]) if text[l.end():r.start()]==" "]

def possible(text,anchor,cue):
    return [(word,i,j) for a,word,i,j in links(text)
            if a==anchor and word.startswith(cue) and len(word)>len(cue)]

def select(prefix):
    req=QUERY.search(prefix)
    if not req:return None,"no_request"
    cue=req["q"]
    all_hits=[]
    for a in (req["a"],req["b"]):
        if not a:continue
        hits=possible(prefix[:req.start()],a,cue)
        if not hits:return None,"missing"
        all_hits.extend(hits)
    if len({t[0] for t in all_hits})!=1:return None,"conflict"
    word,i,j=max(all_hits,key=lambda a:a[1])
    slot,off=divmod(i,4)
    if i<8 or j>len(prefix)-32 or len(word)+off>8 or len(word)>8:return None,"ineligible"
    return (slot,off,cue),"unique"

@torch.no_grad()
def step(base,head,prompts,foil=None):
    if not prompts or any(len(t)!=CTX or any(c not in VOCAB for c in t) for t in prompts):
        raise ValueError(f"expected {CTX} normalized accepted characters per prompt")
    ids=encode(prompts);s=base.prefill(ids);d=base.predict(s)
    assert s.commits==CTX//4 and torch.equal(s.previous,ids[:,-4:])
    d0=d.logits[:,0].softmax(1)
    k=torch.cat((s.kv.k.transpose(1,2).flatten(2),s.kv.v.transpose(1,2).flatten(2)),2)
    ordered=[select(x) for x in prompts]
    sel=[a if a is not None else (2,0,"aa") for a,_ in ordered]
    loc,off,cue=zip(*sel)
    r=torch.arange(len(loc))[:,None]
    loc=torch.tensor(loc)
    q=torch.tensor([([LET.index(c) for c in t]+[26])[:3] for t in cue])
    q=torch.cat((F.one_hot(q,27).flatten(1),F.one_hot(torch.tensor(off),4)),1).float()
    payload=k[r,loc[:,None]+torch.arange(2)].flatten(1)
    word=head(q,payload)
    probs=torch.zeros_like(d0);probs[:,IDS]=word[:,0].softmax(1)
    active=torch.tensor([a is not None for a,_ in ordered])
    mix=torch.where(active[:,None],(1-ALPHA)*d0+ALPHA*probs,d0)
    assert torch.equal(mix[~active],d0[~active]) and (mix>=(1-ALPHA)*d0-1e-7).all()
    diag=dict(base=d0,mix=mix,word=word,active=active,selected=ordered)
    if foil is not None:
        j,offset=map(torch.tensor,zip(*foil))
        other=k[r,j[:,None]+torch.arange(2)].flatten(1)
        fq=torch.cat((q[:,:-4],F.one_hot(offset,4).float()),1)
        diag.update(foil=head(fq,other),zero=head(q,torch.zeros_like(payload)))
    return diag

def main(a):
    torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    b=model(a);head,_=open_read(a.readout)
    prefix=normal(a.prompt.read_text(encoding="utf-8"),VOCAB)[-CTX:]
    v=step(b,head,[prefix])
    ix,why=v["selected"][0]
    prob,classes=v["mix"][0].topk(5)
    print(json.dumps(dict(applied=bool(v["active"][0]),reason=why,source_slot=ix[0] if ix else None,
          top=[dict(char=VOCAB[int(c)],prob=float(p)) for p,c in zip(prob,classes)]),ensure_ascii=False))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("base","readout","prompt"): p.add_argument(k,type=Path)
    main(p.parse_args())
