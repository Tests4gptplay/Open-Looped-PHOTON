"""Exploratory exact-address character reconstruction; not an end-to-end score."""
import argparse
import json
from pathlib import Path

import torch

from kv_c_narrative_retrieval import (
    BOOKS, C_SEED, NHELD, WIDTH, NarrativeReader, family, make_rows,
    read_book, backbone, features,
)


@torch.inference_mode()
def inspect(root, path):
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    writer,sha=backbone('C',C_SEED)
    ck=torch.load(path,map_location='cpu',weights_only=True)
    assert ck['writer_sha']==sha
    h=NarrativeReader().eval()
    h.load_state_dict(ck['head'])
    train=[read_book(root,i) for i in (11,174)]
    results={}
    for book in BOOKS:
        raw=make_rows(read_book(root,book),NHELD,WIDTH,80179+23*book,train)
        x,q,y,loc,near=family(raw,30258+51*book,True,False)
        out=[];wrong=[]
        for i in (0,1):
            mem=h.memory(features(writer,x[i]))
            pred=h.recon(h.take(mem,loc[i])).argmax(2)
            foil=h.recon(h.take(mem,loc[2])).argmax(2)
            out.append(pred==y[i][:,:4])
            wrong.append(foil==y[i][:,:4])
        results[book]={
            'original_character_accuracy':out[0].float().mean(0).tolist(),
            'edited_character_accuracy':out[1].float().mean(0).tolist(),
            'original_name_exact':float(out[0].all(1).float().mean()),
            'edited_name_exact':float(out[1].all(1).float().mean()),
            'both_names_exact':float((out[0].all(1)&out[1].all(1)).float().mean()),
            'wrong_address_original_name_exact':float(wrong[0].all(1).float().mean()),
        }
    return dict(seed=ck['seed'],scope='exploratory true-address literal reconstruction, no stop scored',
                writer_sha=sha,results=results)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('weights',type=Path)
    a=p.parse_args()
    print(json.dumps(inspect(a.data,a.weights),indent=2,allow_nan=False))
