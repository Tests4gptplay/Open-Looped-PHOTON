"""Real held-out next-token runs without equalizing the paired near state."""
import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from kv_repair_distractor import mixed
from open_looped_photon_kv_repair import (
    AcceptedWrite, KV, Reader, VOCAB, cache_features, capture, pair_flip, stat,
)


@torch.no_grad()
def main(a):
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    d=torch.load(a.base,weights_only=True,map_location="cpu")
    r=torch.load(a.reader,weights_only=True,map_location="cpu")
    model=AcceptedWrite(**d["config"]).eval()
    model.load_state_dict(d["state_dict"],strict=True)
    model.write=r["write"]
    model.tail_scale=r["tail_scale"]
    reader=Reader(model.core.d2,model.core.d0,len(VOCAB)).eval()
    reader.load_state_dict(r["reader"],strict=True)
    ids=[VOCAB.index(c) for c in "az"]
    outs={}
    for lag in (4,32):
        data=mixed(128,lag,16533+lag,a.independent)
        (h,k,b,y,_),s=capture(model,data,True,neutralize=False)
        native=reader(h,k,b)
        token=native.argmax(-1,keepdim=True)
        # This is an actual greedy choice, then accepted. It does not read y.
        out=model.accept(s,model.predict(s),token)
        assert out.kv is s.kv and torch.equal(out.pending,token)
        alt=replace(s,kv=KV(pair_flip(s.kv.k),pair_flip(s.kv.v)))
        dec=model.predict(alt)
        donor=reader(dec.token_hidden[:,0],cache_features(alt),dec.logits[:,0])
        both=float(((token.flatten()==y)&(donor.argmax(-1)==pair_flip(y))).float().mean())
        outs[str(lag)]=dict(free=stat(native,y,ids),swapped=stat(donor,pair_flip(y),ids),
                           both_original_and_donor_correct=both,
                           changed_answers=float((token.flatten()!=donor.argmax(-1)).float().mean()))
    print(json.dumps(outs,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("reader",type=Path)
    p.add_argument("--independent",action="store_true")
    main(p.parse_args())
