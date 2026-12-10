"""Independent split audit: no model weights, nothing trained."""
import hashlib
import json
from kv_composite_keys import ALPHABET, MARK, VOCAB, dataset


def describe(ds):
    x, q, y, alt, pos, vo = ds
    rows=x.gather(1,pos*4+(vo+1)%4)
    qset={tuple(r) for r in q.reshape(-1,2).tolist()}
    assert (y!=alt).all().item()
    d=dict(contexts=len(x),sequences=int(x.size(1)),key_compositions=len(qset),
           key_tokens="".join(sorted(VOCAB[i] for i in set(q.flatten().tolist()))),
           marker_count=int(x.eq(MARK).sum()),selected_marker_count=int(rows.eq(MARK).sum()),
           rotation_histogram=[int(((vo+1)%4==j).sum()) for j in range(4)],
           value_alphabet="".join(sorted(VOCAB[i] for i in set(y.flatten().tolist()))),
           distinct_reversal_values=int((y!=y[:,[1,0,3,2]]).sum()),
           tensor_sha256=hashlib.sha256(repr([t.tolist() for t in ds]).encode()).hexdigest())
    return d,qset,set(map(tuple,x.tolist()))


def main():
    train=[describe(dataset(256,1702+j,j,0,[0,1,2])) for j in (2,4)]
    test=[(k,describe(dataset(96,7651+lag,lag,part,rots,mark)))
          for k,lag,part,rots,mark in (("seen_grammar",4,0,[0,1,2],True),("unseen_pairs",4,1,[0,1,2],True),
                                ("unseen_rotation_far",12,1,[3],True),("without_marker",12,1,[3],False))]
    trainkeys=train[0][1]|train[1][1]
    trainx=train[0][2]|train[1][2]
    rows={}
    for name,(d,keys,contents) in test:
        assert not trainx&contents
        assert set(d["key_tokens"])==set(VOCAB[i] for i in ALPHABET.tolist())
        d["seen_training_key_compositions"]=len(trainkeys&keys)
        if name!="seen_grammar":
            assert not trainkeys&keys
        if name=="without_marker":
            assert d["marker_count"]==0
        else:
            assert d["selected_marker_count"]==len(contents)*4
        rows[name]=d
    print(json.dumps(dict(train=[t[0] for t in train],tests=rows),indent=2))


if __name__=="__main__":
    main()
