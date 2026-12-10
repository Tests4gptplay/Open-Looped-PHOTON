"""Infer a slot schema from labeled demonstrations, not an explicit header."""
import argparse
import itertools
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from kv_answer_pairs import load_base
from kv_multikey import SEEDS
from kv_schema_role_swap import ALPH, MARK, Index, Reader, make

ORDERS=torch.tensor(list(itertools.permutations(range(3))))
CASES=("single","ambiguous","complementary","misleading","conflict","none")


def demonstrations(data, case):
    x,q,h,layout,g,y=data
    flip=torch.arange(len(g)).view(-1,2).flip(1).flatten()
    rng=torch.Generator().manual_seed(89727)
    # Exclude both possible target answers and the query symbols in each pair.
    disallowed=torch.cat((q[::2],y.view(-1,2)),1)
    allowed=(ALPH[None,:,None]!=disallowed[:,None,:]).all(-1)
    ranks=[]
    for _ in range(2):
        draw=torch.rand(len(disallowed),len(ALPH),generator=rng).masked_fill(~allowed,2)
        ranks.append(ALPH[draw.argsort(1)[:,:3]].repeat_interleave(2,0))
    z=torch.stack(ranks,1)
    if case in ("ambiguous","complementary"):
        z[:,0,1]=z[:,0,0]
    if case=="complementary":
        z[:,1,2]=z[:,1,1]
    order=layout[:,None].expand(-1,2,-1).clone()
    if case=="misleading":
        order[:,0]=layout[flip]
    if case=="conflict":
        order[:,1]=layout[flip]
    physical=z.gather(2,order)
    count={"none":0,"ambiguous":1,"single":1,"misleading":1,"complementary":2,"conflict":2}[case]
    physical,z=physical[:,:count],z[:,:count]
    seen=(z==ALPH[-2:,None,None,None]).any(0).flatten(1).any(-1)
    if case=="ambiguous":
        assert torch.equal(physical[::2],physical[1::2]) and torch.equal(z[::2],z[1::2])
    return physical,z,seen


class Matcher(nn.Module):
    def __init__(self,emb):
        super().__init__()
        self.emb=nn.Embedding.from_pretrained(emb,freeze=True)
        self.left=nn.Sequential(nn.Linear(emb.size(1),32),nn.GELU(),nn.Linear(32,16))
        self.right=nn.Sequential(nn.Linear(emb.size(1),32),nn.GELU(),nn.Linear(32,16))
        self.bias=nn.Parameter(torch.zeros(()))

    def forward(self,a,b):
        u=F.normalize(self.left(self.emb(a)),dim=-1)
        v=F.normalize(self.right(self.emb(b)),dim=-1)
        return (u*v).sum(-1)*8+self.bias


def fit(emb,seed,full):
    torch.manual_seed(seed)
    net=Matcher(emb)
    syms=ALPH if full else ALPH[:-2]
    a,b=torch.cartesian_prod(syms,syms).T
    truth=(a==b).float()
    weights=torch.where(truth.bool(),len(syms)-1,1)
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    for _ in range(350):
        l=F.binary_cross_entropy_with_logits(net(a,b),truth,weight=weights)
        assert torch.isfinite(l)
        opt.zero_grad(set_to_none=True);l.backward();opt.step()
    with torch.no_grad():
        a,b=torch.cartesian_prod(ALPH,ALPH).T
        predicted=net(a,b)>0
        identical=a==b
        seen=torch.isin(a,syms)&torch.isin(b,syms)
        accuracy=lambda m:float((predicted[m]==identical[m]).float().mean()) if m.any() else None
        audit=dict(seen_pair_accuracy=accuracy(seen),unseen_pair_accuracy=accuracy(~seen),
                   false_matches=int((predicted&~identical).sum()),missed_matches=int((~predicted&identical).sum()))
    return net.eval(),audit


def valid(physical,semantic,matcher=None):
    a,b=torch.broadcast_tensors(physical[:,:,:,None],semantic[:,:,None,:])
    match=(a==b) if matcher is None else matcher(a,b)>0
    compatible=match[:,:,torch.arange(3)[None,:],ORDERS].all(-1)
    return compatible.all(1),compatible


@torch.no_grad()
def report(decoder,data,case,matcher):
    x,q,h,layout,g,y=data
    raw,sem,uses_held=demonstrations(data,case)
    expected,per_row=valid(raw,sem)
    n_expected={"single":1,"ambiguous":2,"complementary":1,"misleading":1,"conflict":0,"none":6}[case]
    assert torch.all(expected.sum(1)==n_expected)
    if case=="complementary":
        assert torch.all(per_row.sum(-1)==2)
    matched,_=valid(raw,sem,matcher)
    coverage=matched.sum(1)==1
    inferred=ORDERS[matched.long().argmax(1)]
    logits,scores,_=decoder(x,q,MARK[inferred])
    hit=logits.argmax(-1)==y
    route=scores.argmax(-1)==g
    flip=torch.arange(len(g)).view(-1,2).flip(1).flatten()
    opposite=logits.argmax(-1)==y[flip]
    return dict(queries=len(y), accepted=int(coverage.sum()), abstained=int((~coverage).sum()),
                correct=int((coverage&hit).sum()), wrong=int((coverage&~hit).sum()),
                correct_slot=int((coverage&route).sum()), opposite_answer=int((coverage&opposite).sum()),
                correct_among_accepted=float(hit[coverage].float().mean()) if coverage.any() else None,
                exact_candidate_set=int((matched==expected).all(-1).sum()),
                held_symbol_contexts=int(uses_held.sum()),
                held_symbol_wrong=int((uses_held&coverage&~hit).sum()),
                distinct_candidates={str(i):int((matched.sum(1)==i).sum()) for i in range(7)})


def main(a):
    torch.set_num_threads(1)
    base,digest=load_base(a.base)
    saved=torch.load(a.adapter,weights_only=True)
    assert saved["base_sha256"]==digest
    emb=base.embed.weight.detach()
    decoder=Index(Reader(emb)).eval().requires_grad_(False)
    decoder.load_state_dict(saved["state"],strict=True)
    data=make(256,98567,held=True)
    x,q,h,_,g,y=data
    with torch.no_grad():
        p,s,_=decoder(x,q,h)
        ceiling=dict(answer=float((p.argmax(-1)==y).float().mean()),
                     top1=float((s.argmax(-1)==g).float().mean()))
    results=[dict(arm="exact",seed=None,cases={c:report(decoder,data,c,None) for c in CASES})]
    for arm in ("learned_all_symbols","learned_held_symbols"):
        for seed in SEEDS:
            net,fit_audit=fit(emb,seed,arm=="learned_all_symbols")
            cases={c:report(decoder,data,c,net) for c in CASES}
            results.append(dict(arm=arm,seed=seed,fit=fit_audit,cases=cases))
    print(json.dumps(dict(base_sha256=digest,torch_version=torch.__version__,header_ceiling=ceiling,
                          runs=results),indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("adapter",type=Path)
    main(p.parse_args())
