"""Measure writer-only collateral effects; the task-trained reader is not applied."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from open_looped_photon_kv_repair import AcceptedWrite
from looped_photon_v07_char_lm import corpus, encode, windows
from looped_photon_v08_oz_replication import oz


@torch.no_grad()
def main(a):
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    tr,held=(corpus if a.book=="alice" else oz)(a.text)
    ts=encode(windows(held,256,37,8192,exclude=tr))
    d=torch.load(a.weights,weights_only=True,map_location="cpu")
    m=AcceptedWrite(**d["config"]).eval()
    m.load_state_dict(d["state_dict"],strict=True)
    res={}
    for name,write,scale in (("native",False,0.),("blend",True,0.),("direct_value",True,2.)):
        m.write,m.tail_scale=write,scale
        out=torch.cat([m.score(x[:,:13],x[:,13:])[0] for x in ts.split(64)])
        y=ts[:,13:]
        ce=F.cross_entropy(out.flatten(0,1),y.flatten(),reduction="none").reshape_as(y)
        res[name]=dict(CE=float(ce.mean()),accuracy=float((out.argmax(-1)==y).float().mean()),
                       first4=float(ce[:,:4].mean()),last12=float(ce[:,-12:].mean()))
    print(json.dumps(dict(positions=256*24,outs=res),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("book",choices=("alice","oz"))
    for k in ("text","weights"):
        p.add_argument(k,type=Path)
    main(p.parse_args())
