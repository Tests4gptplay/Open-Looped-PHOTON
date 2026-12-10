"""Check the frozen structural comparison without loading a model."""
import hashlib
import json
import torch
from kv_coarse_fine_index import dataset, E, R, V


def describe(ds):
    return dict(episodes=len(ds[0]),blocks=ds[0].size(1),queries=ds[1].numel()//3,
                digest=hashlib.sha256(repr([t.tolist() for t in ds]).encode()).hexdigest())


def symbolic(ds):
    # Data-integrity positive control, not a learned model: knows token classes.
    x,q,target,y,changed,vpos=ds
    pick=lambda a,bank: (a*torch.isin(a,bank)).sum(-1)
    qe,qr=pick(q,E),pick(q,R)
    be,br=pick(x,E),pick(x,R)
    matches=(be[:,None,:]==qe[:,:,None])&(br[:,None,:]==qr[:,:,None])
    assert torch.all(matches.sum(-1)==1)
    found=matches.long().argmax(-1)
    assert torch.equal(found,target)
    val=pick(x,V).gather(1,found)
    assert torch.equal(val,y)
    return float((val==y).float().mean())


def main():
    train=[dataset(320,7100+t,t,False) for t in (2,6)]
    regular=dataset(96,7311,6,False)
    a,b=(dataset(96,7312,24,layout) for layout in (False,True))
    fixed_semantics=(torch.equal(a[0].sort(dim=-1).values,b[0].sort(dim=-1).values)
                     and torch.equal(a[1].sort(dim=-1).values,b[1].sort(dim=-1).values)
                     and all(torch.equal(a[j],b[j]) for j in (2,3,4)))
    assert fixed_semantics and not torch.equal(a[0],b[0]) and not torch.equal(a[1],b[1])
    # No exact prompt reuse between train and any same-length test case.
    assert not set(map(tuple,train[1][0].flatten(1).tolist())) & set(map(tuple,regular[0].flatten(1).tolist()))
    for f in [*train,regular,a,b]:
        assert bool((f[3]!=f[4]).all())
    print(json.dumps(dict(train=[describe(d) for d in train],normal=describe(regular),
      far_familiar=describe(a),far_shifted=describe(b),same_logical_far_records_and_queries=fixed_semantics,
      symbolic_schema_positive_control={k:symbolic(v) for k,v in (("normal",regular),("far_familiar",a),("far_shifted",b))}),indent=2))


if __name__=="__main__":
    main()
