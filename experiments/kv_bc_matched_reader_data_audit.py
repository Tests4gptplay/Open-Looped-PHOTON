"""Check no exact held inputs cross the training boundary and reproduce data digests."""
import argparse
import hashlib
import json
from pathlib import Path
import torch

from kv_bc_matched_reader import (
    IDS, SEEDS, WIDTHS, TRAIN_SIZE, HELD_SIZE, annotate, carrier_rows,
    encode, fixtures, pack, read, windows,
)


def run(root, ids=IDS, read_book=read):
    torch.set_num_threads(1)
    tr=[read(root,i) for i in (11,174)]
    held={}
    for i in ids:
        book=read_book(root,i)
        for w in (40,64):
            x=carrier_rows(book,HELD_SIZE,w,831889+37*i+w,tr)
            xx, yy, near, hard=fixtures(x,torch.Generator().manual_seed(191479+11*i+w),3,True)
            fixture_sha=hashlib.sha256(b''.join(pack(t) for t in [*xx,*yy])).hexdigest()
            all_x=torch.cat(xx)
            idx, _, _, _, route=annotate(all_x)
            assert (route[-HELD_SIZE:]==w//4-1).all()
            assert all(torch.equal(xx[0][:,-8:],target[:,-8:]) for target in xx[1:4])
            assert torch.equal(xx[0][:,:-4],xx[4][:,:-4])
            assert not torch.equal(xx[0],xx[4])
            population=set(map(bytes, all_x.tolist()))
            assert len(population)==7*HELD_SIZE
            held[f'{i}/{w}']=(population,dict(fixture_sha=fixture_sha,near=int(near.sum()),far=int((~near).sum()),
                                           hard=int(hard.sum()),rows=len(population)))
    train={}
    for seed in SEEDS:
        sha=hashlib.sha256(); rendered=set()
        for w in WIDTHS:
            x=encode(windows(tr[0],TRAIN_SIZE//2,w,seed+29*w)+windows(tr[1],TRAIN_SIZE//2,w,seed+31*w))
            p,y,m=fixtures(x,torch.Generator().manual_seed(seed+320143+w),3)
            sha.update(pack(p)+pack(y)+pack(m)); rendered.update(map(bytes,p.tolist()))
        found={k:len(p & rendered) for k,(p,_) in held.items()}
        assert not any(found.values())
        train[seed]=dict(ordered_dataset_sha=sha.hexdigest(),exact_rendered_overlap=found,unique_train=len(rendered))
    return dict(train=train,held={k:v for k,(_,v) in held.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('--continuation',action='store_true')
    args=p.parse_args()
    if args.continuation:
        from kv_anchor_suffix_tune import novel
        from kv_bc_matched_reader_extension import HELD
        out=run(args.data,ids=tuple(HELD),read_book=lambda root,i:novel(root/f'{i}.txt',HELD[i]))
    else:
        out=run(args.data)
    print(json.dumps(out,indent=2,allow_nan=False))
