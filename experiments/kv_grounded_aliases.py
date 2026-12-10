"""Ground demonstration aliases in descriptions, then resolve a field layout."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import re

import torch
from torch import nn
from torch.nn import functional as F

from kv_answer_pairs import load_base
from kv_demonstration_schema import demonstrations, ORDERS, valid
from kv_multikey import SEEDS
from kv_schema_role_swap import ALPH, MARK, Index, Reader, make

MAT=(("copper","cupric"),("silver","argent"),("gold","golden"))
SHAPE=(("disc","disk"),("ring","annulus"),("bar","rod"))
TRAIN=("a {m} object shaped like a {s}","material is {m} and form is {s}",
       "the {s} is made of {m}","{m} finder item with {s} form")
GLOSS=("Catalogue: {s}; composition [{m}].","Recorded under {m}, with profile {s}.")
SUPPORT=("Pick the {s} variant fashioned from {m}.","The piece in {m} has an outline like a {s}.")
CASES={"single":"single","complementary":"complementary","conflict":"conflict",
       "misleading":"misleading","ambiguous":"ambiguous","missing_glossary":"single",
       "corrupted_glossary":"single","none":"none"}
ARMS=("surface_exact","jaccard","material_only","shape_only","oracle")


def words(s):
    return re.findall(r"[a-z]+",s.lower())


def surface(code,variant,template):
    m,s=divmod(code,3)
    return template.format(m=MAT[m][variant],s=SHAPE[s][variant])


def design():
    train=[(t.format(m=m,s=s),(a,b))
           for a,b in itertools.product(range(3),repeat=2) if a!=b
           for m,s,t in itertools.product(MAT[a],SHAPE[b],TRAIN)]
    test=[(t.format(m=m,s=s),(a,b))
          for a,b in itertools.product(range(3),repeat=2)
          for m,s,t in itertools.product(MAT[a],SHAPE[b],GLOSS+SUPPORT)]
    assert not ({t for t,_ in train}&{t for t,_ in test})
    return train,test


class AttributeDecoder(nn.Module):
    def __init__(self,vocab):
        super().__init__()
        self.vocab=vocab
        self.proj=nn.Linear(len(vocab),6)

    def vectorize(self,strings):
        out=torch.zeros(len(strings),len(self.vocab))
        for row, s in enumerate(strings):
            for token in set(words(s))&self.vocab.keys():
                out[row,self.vocab[token]]=1
        return out

    def forward(self,x):
        return self.proj(x).reshape(-1,2,3)

    def decode(self,strings):
        with torch.no_grad():
            p=self(self.vectorize(strings)).argmax(-1)
            return (3*p[:,0]+p[:,1]).tolist()


def fit(seed):
    torch.manual_seed(seed)
    train,test=design()
    vocab={w:i for i,w in enumerate(sorted({w for t,_ in train for w in words(t)}))}
    net=AttributeDecoder(vocab)
    x=net.vectorize([t for t,_ in train]); y=torch.tensor([p for _,p in train])
    opt=torch.optim.AdamW(net.parameters(),lr=.03)
    for _ in range(200):
        loss=F.cross_entropy(net(x).flatten(0,1),y.flatten())
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    yy=torch.tensor([p for _,p in test])
    pred=torch.tensor([divmod(i,3) for i in net.decode([p for p,_ in test])])
    novel=(yy[:,0]==yy[:,1])
    negatives=[]; answers=[]
    for m in range(3):
        for x,y in itertools.permutations(range(3),2):
            negatives.append(f"Not a {SHAPE[x][0]}; it is a {SHAPE[y][0]} made from {MAT[m][0]}.")
            answers.append(3*m+y)
    neg=net.decode(negatives)
    for m in range(3):
        for x,y in itertools.combinations(range(3),2):
            i=m*6+list(itertools.permutations(range(3),2)).index((x,y))
            j=m*6+list(itertools.permutations(range(3),2)).index((y,x))
            assert torch.equal(net.vectorize([negatives[i]])[0],net.vectorize([negatives[j]])[0])
            assert answers[i]!=answers[j] and neg[i]==neg[j]
    return net.eval(),dict(negation_cases=len(neg),negation_joint=sum(p==y for p,y in zip(neg,answers))/len(neg),
                            train_descriptions=len(train),test_descriptions=len(test),
                            held_attribute_pairs=int(novel.sum()),
                            all_joint=float((pred==yy).all(-1).float().mean()),
                            held_joint=float((pred[novel]==yy[novel]).all(-1).float().mean()))


def episode(data):
    _,z,_=demonstrations(data,"single")
    rng=torch.Generator().manual_seed(70211)
    n=len(z)//2
    codes=torch.empty((n,9),dtype=torch.long)
    variants=torch.randint(2,(n,9),generator=rng)
    marked=[]
    for i in range(n):
        ids=(z[2*i,0,:,None]==ALPH).long().argmax(1).tolist()
        assert len(set(ids))==3
        m,s=torch.randint(3,(2,),generator=rng).tolist()
        p,q=torch.randint(1,3,(2,),generator=rng).tolist()
        c=[3*m+s,3*m+(s+p)%3,3*((m+q)%3)+s]
        rest=[j for j in range(9) if j not in c]
        ids_left=[j for j in range(9) if j not in ids]
        codes[i,ids]=torch.tensor(c)
        codes[i,ids_left]=torch.tensor(rest)[torch.randperm(6,generator=rng)]
        marked.append(ids)
    return codes.repeat_interleave(2,0),variants.repeat_interleave(2,0),marked


def case_inputs(data,case,book,variants,indices):
    raw,sem,_=demonstrations(data,CASES[case])
    gold,_=valid(raw,sem)
    raw=(raw[:,:,:,None]==ALPH).long().argmax(-1)
    sem=(sem[:,:,:,None]==ALPH).long().argmax(-1)
    glossary=book.clone()
    if case=="corrupted_glossary":
        for i,(e,p,_) in enumerate(indices):
            glossary[2*i:2*i+2,[e,p]]=book[2*i:2*i+2,[p,e]]
    def render(index, codes, v, temps, opposite):
        n,d,k=index.shape
        out=[]; ids=[]
        for i in range(n):
            for j in range(d):
                for k, token in enumerate(index[i,j].tolist()):
                    code=int(codes[i,token]); variant=int(v[i,token])^opposite
                    out.append(surface(code,variant,temps[(i//2+j+k)%len(temps)]));ids.append(code)
        return out,torch.tensor(ids,dtype=torch.long).reshape(index.shape)
    left,lc=render(raw,glossary,variants,GLOSS,0)
    right,rc=render(sem,book,variants,SUPPORT,1)
    if case=="missing_glossary":
        left=[""]*len(left)
    return raw.shape,left,right,lc,rc,gold


def candidate_set(case,pack,arm,net):
    shape,left,right,lc,rc,_=pack
    if shape[1]==0:
        return torch.ones((shape[0],6),dtype=torch.bool)
    if case=="missing_glossary":
        return torch.zeros((shape[0],6),dtype=torch.bool)
    if arm=="surface_exact":
        l,r=[torch.tensor(v).reshape(shape) for v in ([0]*len(left),[1]*len(right))]
        assert not (set(left)&set(right))
        match=l.unsqueeze(-1)==r.unsqueeze(-2)
    elif arm=="jaccard":
        l,r=[list(map(lambda s:set(words(s)),text)) for text in (left,right)]
        test=[]
        for j in range(0,len(l),3):
            test.extend(len(a&b)/len(a|b)>=.30 for a in l[j:j+3] for b in r[j:j+3])
        match=torch.tensor(test).reshape(*shape,3)
    else:
        if arm=="learned":
            lc=torch.tensor(net.decode(left)).reshape(shape)
            rc=torch.tensor(net.decode(right)).reshape(shape)
        if arm=="material_only":
            lc,rc=lc//3,rc//3
        if arm=="shape_only":
            lc,rc=lc%3,rc%3
        match=lc.unsqueeze(-1)==rc.unsqueeze(-2)
    return match[:,:,torch.arange(3)[None,:],ORDERS].all(-1).all(1)


@torch.no_grad()
def read(model,data,candidates,gold):
    x,q,h,role,g,y=data
    ok=candidates.sum(-1)==1
    guess=ORDERS[candidates.long().argmax(1)]
    l,s,_=model(x,q,MARK[guess])
    flip=torch.arange(len(y)).view(-1,2).flip(1).flatten()
    a=l.argmax(-1)
    return dict(queries=len(y),accepted=int(ok.sum()),correct=int((ok&(a==y)).sum()),
                wrong=int((ok&(a!=y)).sum()),opposite=int((ok&(a==y[flip])).sum()),
                right_slot=int((ok&(s.argmax(-1)==g)).sum()),
                exact_candidate_set=int((candidates==gold).all(-1).sum()),
                candidate_counts=[int((candidates.sum(-1)==i).sum()) for i in range(7)])


def main(a):
    torch.set_num_threads(1)
    base,digest=load_base(a.base)
    ck=torch.load(a.adapter,weights_only=True)
    assert ck["base_sha256"]==digest
    model=Index(Reader(base.embed.weight.detach())).eval().requires_grad_(False)
    model.load_state_dict(ck["state"],strict=True)
    data=make(256,190481,held=True)
    book,var,indices=episode(data)
    inputs={c:case_inputs(data,c,book,var,indices) for c in CASES}
    expected={"single":1,"complementary":1,"misleading":1,"conflict":0,"ambiguous":2,"none":6,
              "missing_glossary":0,"corrupted_glossary":1}
    # Check whether a wrong but consistent glossary changes the schema, rather than merely hiding it.
    gold={c:candidate_set(c,v,"oracle",None) for c,v in inputs.items()}
    assert all(torch.all(gold[c].sum(1)==n) for c,n in expected.items())
    assert torch.equal(gold["corrupted_glossary"],gold["misleading"])
    results=[]
    for arm,seed in [(arm,None) for arm in ARMS]+[("learned",seed) for seed in SEEDS]:
        net,audit=fit(seed) if arm=="learned" else (None,None)
        rr={c:read(model,data,candidate_set(c,v,arm,net),gold[c]) for c,v in inputs.items()}
        if arm=="oracle":
            assert rr["single"]["correct"]==len(data[0]) and rr["conflict"]["accepted"]==0
        results.append(dict(arm=arm,seed=seed,parser=audit,cases=rr))
    print(json.dumps(dict(base_sha256=digest,adapter_sha256=hashlib.sha256(a.adapter.read_bytes()).hexdigest(),
        torch_version=torch.__version__,runs=results),indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("adapter",type=Path)
    main(p.parse_args())
