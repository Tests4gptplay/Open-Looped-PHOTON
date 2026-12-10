"""Bind explicit polarity cues to mentions; intersect per-example layout sets."""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
import re

import torch
from torch import nn
from torch.nn import functional as F

import kv_grounded_aliases as A
from kv_answer_pairs import load_base
from kv_factorized_polarity import M,S
from kv_multikey import SEEDS
from kv_schema_role_swap import Index,Reader,make

CUES={"reject":-1,"not":-1,"never":-1,"denied":-1,"excluded":-1,
      "use":1,"choose":1,"select":1,"affirmed":1,"confirmed":1}
TRAIN=(
    "{m}; reject the {n}; use the {y}",
    "{m}; the {y} is affirmed; the {n} is denied",
    "{m}; select a {y}; never the {n}; not urgent",
    "not urgent; {m}; the {n} option is excluded; choose a {y}",
)
TEST=(
    "record {m}; the {n} is excluded; use that {y}; not urgent",
    "never urgent; for {m}; choose a {y}; not the {n}",
    "material {m}; the {y} has been confirmed; the {n} decision is denied",
    "material {m}; reject that {n}; the {y} is affirmed; not urgent",
)


def extract(text):
    # The delimiter lexicon is explicit. Cue matching is tested only in this grammar.
    terms=[]; clause=[]
    for i,v in enumerate(re.split(r"[;.!?]", text)):
        for w in A.words(v):
            terms.append(w);clause.append(i)
    mat={M[w] for w in terms if w in M}
    assert len(mat)==1
    shapes=[(i,S[w]) for i,w in enumerate(terms) if w in S]
    cues=[(i,CUES[w]) for i,w in enumerate(terms) if w in CUES]
    features=[]
    for i,sign in cues:
        features.append([[float(clause[i]==clause[j]), float(i<j), abs(i-j)/16,
                          abs(clause[i]-clause[j])/4, float(sign==1)] for j,_ in shapes])
    return mat.pop(),shapes,cues,clause,features


def examples(templates):
    for t,m,(n,y),v in itertools.product(templates,range(3),itertools.permutations(range(3),2),range(2)):
        text=t.format(m=A.MAT[m][v],n=A.SHAPE[n][v],y=A.SHAPE[y][v])
        yield text,m,n,y


def fit(seed):
    torch.manual_seed(seed)
    model=nn.Sequential(nn.Linear(5,16),nn.GELU(),nn.Linear(16,1))
    features=[];labels=[]
    for desc,m,n,y in examples(TRAIN):
        _,shape,cues,clauses,f=extract(desc)
        for (i,sign),items in zip(cues,f):
            for (j,z),v in zip(shape,items):
                features.append(v)
                labels.append(float(clauses[i]==clauses[j] and z==(y if sign>0 else n)))
    x=torch.tensor(features);p=torch.tensor(labels)
    opt=torch.optim.AdamW(model.parameters(),lr=.01)
    for _ in range(180):
        loss=F.binary_cross_entropy_with_logits(model(x).squeeze(-1),p)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    return model.eval()


@torch.no_grad()
def scope(text,method,model):
    m,mentions,cues,clause,f=extract(text)
    if not cues:
        return {3*m+mentions[0][1]} if len(mentions)==1 else set()
    if not mentions:
        return set()
    allowed=set(range(3))
    if method=="learned":
        logits=model(torch.tensor(f)).squeeze(-1)
    for k,(i,sign) in enumerate(cues):
        if method=="closest":
            ids=[min(range(len(mentions)),key=lambda j:abs(i-mentions[j][0]))]
        elif method=="clause":
            ids=[j for j,(pos,_) in enumerate(mentions) if clause[i]==clause[pos]]
        else:
            ids=(logits[k]>0).nonzero().flatten().tolist()
        if not ids:
            # A cue with no shape in its clause can be irrelevant ("not urgent").
            if any(clause[i]==clause[pos] for pos,_ in mentions):
                return set()
            continue
        if len(ids)!=1:
            return set()
        z=mentions[ids[0]][1]
        allowed=allowed&{z} if sign>0 else allowed-{z}
    return {3*m+z for z in allowed}


def plan(data,book,var,ids,case):
    source="single" if case in ("neg_only","swap") else case
    pack=A.case_inputs(data,source,book,var,ids)
    sh,left,_,lc,rc,_=pack
    flat=rc.reshape(-1).tolist()
    right=[];oracle=[]
    for i,c in enumerate(flat):
        m,y=divmod(c,3)
        col=i%3
        v=(i//3+col)%2
        n=(y+1+(i%2))%3
        if source=="single" and col<2:
            other=flat[i+1] if col==0 else flat[i-1]
            assert other//3==m
            n=other%3
        if case=="neg_only":
            if col<2:
                n=3-y-n
            right.append(f"catalogue {A.MAT[m][v]}; that {A.SHAPE[n][v]} is excluded; not urgent")
            oracle.append({3*m+j for j in range(3) if j!=n})
            continue
        if case=="swap" and col<2:
            n,y=y,n
        right.append(TEST[(i//3+col)%len(TEST)].format(m=A.MAT[m][v],n=A.SHAPE[n][v],y=A.SHAPE[y][v]))
        oracle.append({3*m+y})
    return sh,left,right,lc,oracle


def pools(plan,method,model,missing=False):
    sh,left,right,lc,oracle=plan
    if missing:
        return torch.zeros((sh[0],sh[1],6),dtype=torch.bool)
    choices=oracle if method=="oracle" else [scope(t,method,model) for t in right]
    membership=torch.tensor([[i in c for i in range(9)] for c in choices],dtype=torch.bool).reshape(*sh,9)
    lookup=lc.unsqueeze(-1).expand(*sh,3).transpose(-1,-2)
    matrix=membership.gather(-1,lookup).transpose(-1,-2)
    # matrix[..., physical position, semantic role]
    return matrix[:,:,torch.arange(3)[None,:],A.ORDERS].all(-1)


def run(a):
    torch.set_num_threads(1)
    base,digest=load_base(a.base)
    ck=torch.load(a.adapter,weights_only=True)
    assert ck["base_sha256"]==digest
    reader=Index(Reader(base.embed.weight.detach())).eval().requires_grad_(False)
    reader.load_state_dict(ck["state"],strict=True)
    data=make(256,77143,held=True)
    book,var,ids=A.episode(data)
    cases=("single","complementary","conflict","swap","missing_glossary","neg_only")
    plans={c:plan(data,book,var,ids,c) for c in cases}
    assert all(Counter(A.words(x))==Counter(A.words(y)) for x,y in zip(plans["single"][2],plans["swap"][2]))
    expected={"single":1,"complementary":1,"conflict":0,"swap":1,"missing_glossary":0,"neg_only":2}
    oracle={c:pools(p,"oracle",None,c=="missing_glossary") for c,p in plans.items()}
    for c,v in oracle.items():
        assert torch.all(v.all(1).sum(-1)==expected[c])
    assert torch.all(oracle["complementary"].sum(-1)==2)
    texts=list(examples(TEST))
    assert not {t[0] for t in texts}&{t[0] for t in examples(TRAIN)}
    out=[]
    for method,seed in [("oracle",None),("closest",None),("clause",None)]+[("learned",s) for s in SEEDS]:
        model=fit(seed) if seed is not None else None
        scores={}
        for c,p in plans.items():
            supports=pools(p,method,model,c=="missing_glossary")
            if c=="complementary":
                # Force a deterministic top-1 independently, before seeing the other example.
                one=F.one_hot(supports.long().argmax(-1),6).bool()&supports.any(-1,keepdim=True)
                scores["complementary_forced"] = A.read(reader,data,one.all(1),oracle[c].all(1))
            scores[c]=A.read(reader,data,supports.all(1),oracle[c].all(1))
        accuracy=None if method=="oracle" else sum(scope(t,method,model)=={3*m+y} for t,m,n,y in texts)/len(texts)
        out.append(dict(arm=method,seed=seed,held_parser_accuracy=accuracy,cases=scores))
    print(json.dumps(dict(base_sha256=digest,torch_version=torch.__version__,held_strings=len(texts),runs=out),indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("adapter",type=Path)
    run(p.parse_args())
