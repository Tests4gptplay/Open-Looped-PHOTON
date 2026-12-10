"""Test order-sensitive negation from description decoding to slot selection."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import kv_grounded_aliases as alias
from kv_answer_pairs import load_base
from kv_multikey import SEEDS
from kv_schema_role_swap import Index, Reader, make

TRAIN_NEG=(
    "not the {n} but a {y} of {m}",
    "{m} is no {n}; instead it has {y} form",
    "the {n} label is wrong; the {m} one is a {y}",
    "{m}: reject {n}; use {y}",
    "the {y} is {m}; not the {n}",
    "use {y} for {m}; reject {n}",
    "{m} has {y} form and no {n}",
    "the {y} is correct; the {n} label is wrong for {m}",
)
CORE=(
    "catalogue says {m}; not a {n}, choose the {y}",
    "for {m}, reject the {n} label; its shape is {y}",
    "in {m}, the {y} is correct, not the {n}",
    "record a {y} for {m}; no {n} is present",
)
POST=(
    "the {n} is not correct; the {y} is right for {m}",
    "for {m} use the {y}; the {n} is not acceptable",
)


def examples(templates,training=False):
    rows=[]
    for t,m,(a,b),variant in itertools.product(templates,range(3),itertools.combinations(range(3),2),range(2)):
        p=t.format(m=alias.MAT[m][variant],n=alias.SHAPE[a][variant],y=alias.SHAPE[b][variant])
        q=t.format(m=alias.MAT[m][variant],n=alias.SHAPE[b][variant],y=alias.SHAPE[a][variant])
        assert Counter(alias.words(p))==Counter(alias.words(q)) and p!=q
        rows.extend((text,m*3+gold,t.index("{y}")<t.index("{n}"))
                    for text,gold in ((p,b),(q,a)) if not training or m!=gold)
    return rows


def dataset():
    old,_=alias.design()
    pos=[(s,3*m+h,None) for s,(m,h) in old]
    tr=pos+examples(TRAIN_NEG,training=True)
    a,b=examples(CORE),examples(POST)
    assert set(x[0] for x in tr).isdisjoint(x[0] for x in a+b)
    return tr,a,b


class Encoder(nn.Module):
    def __init__(self,vocab,ordered):
        super().__init__()
        self.vocab=vocab
        self.emb=nn.Embedding(len(vocab)+2,24,padding_idx=0)
        # Both controls consume the same terms; the GRU additionally sees sequence order.
        self.seq=nn.GRU(24,24,batch_first=True,bidirectional=True) if ordered else None
        self.out=nn.Sequential(nn.Linear(48 if ordered else 24,24),nn.GELU(),nn.Linear(24,6))

    def tokens(self,strings):
        r=[[self.vocab.get(w,1) for w in alias.words(s)] for s in strings]
        if self.seq is None:
            r=[sorted(x) for x in r]
        n=max((len(x) for x in r),default=1)
        return torch.tensor([x+[0]*(n-len(x)) for x in r])

    def forward(self,t):
        mask=t.ne(0)
        e=self.emb(t)
        if self.seq is not None:
            packed=nn.utils.rnn.pack_padded_sequence(e,mask.sum(1).clamp_min(1).cpu(),batch_first=True,enforce_sorted=False)
            h,_=self.seq(packed)
            e,_=nn.utils.rnn.pad_packed_sequence(h,batch_first=True,total_length=t.size(1))
        pooled=(e*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        return self.out(pooled).view(-1,2,3)

    @torch.no_grad()
    def decode(self,strings):
        if not strings:
            return []
        out=[]
        for i in range(0,len(strings),256):
            t=self.tokens(strings[i:i+256])
            p=self(t).argmax(-1)
            out.extend((3*p[:,0]+p[:,1]).tolist())
        return out


class Mention:
    def __init__(self,last):
        self.last=last
    def decode(self,strings):
        m={k:i for i,row in enumerate(alias.MAT) for k in row}
        s={k:i for i,row in enumerate(alias.SHAPE) for k in row}
        out=[]
        for line in strings:
            w=alias.words(line)
            mat=next(m[k] for k in w if k in m)
            shapes=[s[k] for k in w if k in s]
            out.append(3*mat+shapes[-1 if self.last else 0])
        return out


def fit(train,seed,ordered):
    torch.manual_seed(seed)
    vocab={term:i+2 for i,term in enumerate(sorted({w for s,_,_ in train for w in alias.words(s)}))}
    model=Encoder(vocab,ordered)
    x=model.tokens([r[0] for r in train])
    y=torch.tensor([divmod(r[1],3) for r in train])
    opt=torch.optim.AdamW(model.parameters(),lr=.004)
    rnd=torch.Generator().manual_seed(seed+6304)
    for _ in range(320):
        ix=torch.randint(len(x),(48,),generator=rnd)
        l=F.cross_entropy(model(x[ix]).flatten(0,1),y[ix].flatten())
        assert torch.isfinite(l)
        opt.zero_grad(set_to_none=True);l.backward();opt.step()
    return model.eval()


def parser(net,data):
    pred=torch.tensor(net.decode([x[0] for x in data]))
    gold=torch.tensor([x[1] for x in data])
    first=torch.tensor([x[2] for x in data])
    held=gold//3==gold%3
    hits=pred==gold
    return dict(rows=len(data), joint=float(hits.float().mean()),
                both=float(hits.reshape(-1,2).all(1).float().mean()),
                affirmed_first=float(hits[first].float().mean()),
                affirmed_last=float(hits[~first].float().mean()),
                held_combinations=float(hits[held].float().mean()))


def described(plain,case,swap=False):
    shape,left,old_right,lc,rc,gold=plain
    r=rc.reshape(-1).tolist()
    right=[];out=r.copy()
    for i,c in enumerate(r):
        m,y=divmod(c,3)
        pos=i%3
        n=(y+1+i%2)%3
        if case=="single" and pos<2:
            other=r[i+1] if pos==0 else r[i-1]
            assert other//3==m and other%3!=y
            n=other%3
        is_swapped=swap and pos<2
        if is_swapped:
            n,y=y,n
            out[i]=3*m+y
        variant=(i//3+i%3)%2
        right.append(CORE[(i//3+i%3)%len(CORE)].format(m=alias.MAT[m][variant],
                          n=alias.SHAPE[n][variant],y=alias.SHAPE[y][variant]))
    return shape,left,right,lc,torch.tensor(out,dtype=torch.long).reshape(rc.shape),gold


def main(a):
    torch.set_num_threads(1)
    train,core,post=dataset()
    base,digest=load_base(a.base)
    ck=torch.load(a.adapter,weights_only=True)
    assert ck["base_sha256"]==digest
    decoder=Index(Reader(base.embed.weight.detach())).eval().requires_grad_(False)
    decoder.load_state_dict(ck["state"],strict=True)
    data=make(256,49116,held=True)
    book,var,indices=alias.episode(data)
    cases=("single","complementary","conflict","missing_glossary")
    raw={c:alias.case_inputs(data,c,book,var,indices) for c in cases}
    cases_data={c:described(p,c) for c,p in raw.items()}
    cases_data["assertion_swap"]=described(raw["single"],"single",swap=True)
    assert all(Counter(alias.words(x))==Counter(alias.words(y))
               for x,y in zip(cases_data["single"][2],cases_data["assertion_swap"][2]))
    pools={c:alias.candidate_set(c,p,"oracle",None) for c,p in cases_data.items()}
    assert torch.equal(pools["assertion_swap"],alias.candidate_set("misleading",alias.case_inputs(data,"misleading",book,var,indices),"oracle",None))
    results=[]
    for arm,seed in [("oracle",None),("first",None),("last",None)]+[(m,s) for m in ("bow","gru") for s in SEEDS]:
        net=None if arm=="oracle" else Mention(arm=="last") if arm in ("first","last") else fit(train,seed,arm=="gru")
        diagnostics=None if net is None else dict(core=parser(net,core),postposed=parser(net,post))
        case_scores={c:alias.read(decoder,data,alias.candidate_set(c,p,"oracle" if arm=="oracle" else "learned",net),pools[c]) for c,p in cases_data.items()}
        if arm=="bow":
            assert diagnostics["core"]["both"]==0 and diagnostics["core"]["joint"]<=.5
        if arm=="oracle":
            assert case_scores["single"]["correct"]==512 and case_scores["assertion_swap"]["opposite"]==512
        results.append(dict(arm=arm,seed=seed,parser=diagnostics,cases=case_scores))
    print(json.dumps(dict(base_sha256=digest,adapter_sha256=hashlib.sha256(a.adapter.read_bytes()).hexdigest(),
                         torch_version=torch.__version__,training_rows=len(train),runs=results),indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("adapter",type=Path)
    main(p.parse_args())
