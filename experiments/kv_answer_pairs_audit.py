"""Audit the fixed examples without loading an experimental checkpoint."""
import hashlib
import json
import torch

from kv_answer_pairs import examples
from kv_field_rearrangement import views


def digest(t):
    return hashlib.sha256(repr([x.tolist() for x in t]).encode()).hexdigest()


def main():
    train={}
    for t in (2,6):
        x,target,other,q,y,alt=examples(640,5728+t,t)
        assert torch.all(y!=alt)
        assert torch.all((x!=target).sum((1,2))==1)
        assert torch.all((x!=other).sum((1,2))==1)
        pos=(x!=target).reshape(len(x),-1).long().argmax(1)
        other_pos=(x!=other).reshape(len(x),-1).long().argmax(1)
        assert (pos//4!=other_pos//4).all()
        train[str(t)]=dict(episodes=len(x)//2,triplets=len(x),digest=digest((x,target,other,q,y,alt)))
    d=views(128,43532)
    a,b=d["familiar"],d["both"]
    assert torch.equal(a[0].sort(-1).values,b[0].sort(-1).values)
    assert torch.equal(a[1].sort(-1).values,b[1].sort(-1).values)
    assert all(torch.equal(a[i],b[i]) for i in (2,3,4))
    print(json.dumps(dict(train=train,eval=dict(episodes=128,queries=256,familiar_digest=digest(a),
                                               rearranged_digest=digest(b),same_records_queries_and_labels=True)),indent=2))


if __name__=="__main__":
    main()
