"""Factorized polarity over mentions, then recover their original identities."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import kv_grounded_aliases as alias
import kv_ordered_negation as prior
from kv_answer_pairs import load_base
from kv_multikey import SEEDS
from kv_schema_role_swap import Index, Reader, make

M={word:i for i,r in enumerate(alias.MAT) for word in r}
S={word:i for i,r in enumerate(alias.SHAPE) for word in r}
FRESH=(
    "for the {m} item reject {n}; the correct shape is {y}",
    "use the {y} for this {m} object, not the {n}",
)
FRESH_POST=(
    "the {n} guess is not correct; use {y} for {m}",
    "{m}: select {y}; the {n} option is not correct",
)


class Scope(nn.Module):
    def __init__(self,train):
        super().__init__()
        terms=sorted({w for s,_,_ in train for w in alias.words(s)}-M.keys()-S.keys())
        self.vocab={w:i+4 for i,w in enumerate(terms)}
        self.emb=nn.Embedding(len(terms)+4,24,padding_idx=0)
        self.gru=nn.GRU(24,24,batch_first=True,bidirectional=True)
        self.score=nn.Linear(48,1)

    def inputs(self,strings):
        tokens=[alias.words(x) for x in strings]
        length=max(map(len,tokens))
        proxy=[]; ids=[]; materials=[]
        for row in tokens:
            mat={M[w] for w in row if w in M};assert len(mat)==1
            materials.append(mat.pop())
            proxy.append([2 if w in S else 3 if w in M else self.vocab.get(w,1) for w in row]+[0]*(length-len(row)))
            ids.append([S.get(w,-1) for w in row]+[-1]*(length-len(row)))
        return torch.tensor(proxy),torch.tensor(ids),torch.tensor(materials)

    def forward(self,x):
        e=self.emb(x)
        p=nn.utils.rnn.pack_padded_sequence(e,x.ne(0).sum(1).cpu(),batch_first=True,enforce_sorted=False)
        h,_=self.gru(p)
        h,_=nn.utils.rnn.pad_packed_sequence(h,batch_first=True,total_length=x.size(1))
        return self.score(h).squeeze(-1).masked_fill(x!=2,-torch.inf)

    @torch.no_grad()
    def decode(self,strings):
        out=[]
        for j in range(0,len(strings),256):
            t,sh,m=self.inputs(strings[j:j+256])
            i=self(t).argmax(-1);y=sh[torch.arange(len(i)),i]
            assert torch.all(y>=0)
            out.extend((m*3+y).tolist())
        return out


def fit(train,seed):
    torch.manual_seed(seed)
    model=Scope(train)
    tokens,identity,_=model.inputs([r[0] for r in train])
    match=(identity==torch.tensor([x[1]%3 for x in train])[:,None])
    assert torch.all(match.sum(1)==1)
    target=match.long().argmax(1)
    opt=torch.optim.AdamW(model.parameters(),lr=.004)
    rng=torch.Generator().manual_seed(seed+6304)
    for _ in range(320):
        i=torch.randint(len(tokens),(48,),generator=rng)
        loss=F.cross_entropy(model(tokens[i]),target[i]);assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    return model.eval()


def main(a):
    torch.set_num_threads(1)
    train,core,post=prior.dataset()
    extra=prior.examples(FRESH);extra_post=prior.examples(FRESH_POST)
    assert {x[0] for x in extra+extra_post}.isdisjoint(x[0] for x in train+core+post)
    base,digest=load_base(a.base)
    ck=torch.load(a.adapter,weights_only=True)
    assert ck["base_sha256"]==digest
    decoder=Index(Reader(base.embed.weight.detach())).eval().requires_grad_(False)
    decoder.load_state_dict(ck["state"],strict=True)
    data=make(256,49116,held=True)
    book,var,indices=alias.episode(data)
    cases=("single","complementary","conflict","missing_glossary")
    raw={c:alias.case_inputs(data,c,book,var,indices) for c in cases}
    vals={c:prior.described(p,c) for c,p in raw.items()}
    vals["assertion_swap"]=prior.described(raw["single"],"single",swap=True)
    oracle={c:alias.candidate_set(c,p,"oracle",None) for c,p in vals.items()}
    rows=[]
    for seed in SEEDS:
        net=fit(train,seed)
        checks={k:prior.parser(net,v) for k,v in (("core",core),("postposed",post),("fresh",extra),("fresh_postposed",extra_post))}
        scores={c:alias.read(decoder,data,alias.candidate_set(c,p,"learned",net),oracle[c]) for c,p in vals.items()}
        rows.append(dict(seed=seed,parser=checks,cases=scores))
    print(json.dumps(dict(base_sha256=digest,training_rows=len(train),runs=rows),indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("adapter",type=Path)
    main(p.parse_args())
