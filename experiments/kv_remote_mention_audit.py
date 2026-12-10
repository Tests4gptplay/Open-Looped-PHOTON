"""Exploratory audit: was the edited span stored and selected?"""
import argparse
import json
from pathlib import Path

import torch

import kv_native_stream_readout as e
import kv_remote_mention as r


@torch.no_grad()
def main(a):
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    train,held=(e.alice if a.book=="alice" else e.oz)(a.text)
    cfg=torch.load(a.base,weights_only=True)
    m=e.StreamingReadout(**cfg["config"]).eval()
    m.load_state_dict(cfg["state_dict"],strict=True)
    ck=torch.load(a.prior,weights_only=True)
    out={}
    for study in ("names","lexical"):
        rows=r.choose(a.book,train,held,study)
        original=r.prefix_states(m,[x["original"] for x in rows])
        edited=r.prefix_states(m,[x["edited"] for x in rows])
        h,k,v,b=original
        head=e.Readout(h.size(-1),k.size(-1)).eval()
        head.load_state_dict(ck["reader"],strict=True)
        _,original_ids=head(*original,"top2",indices=True)
        _,edited_ids=head(*edited,"top2",indices=True)
        rec=[]
        for i,row in enumerate(rows):
            start=row["mention_offset"]-(row["offset"]-r.PREFIX)
            groups=range(start//4,(start+len(row["target"])-1)//4+1)
            assert max(groups)<k.size(1)
            idx=list(groups)
            kd=float((k[i,idx]-edited[1][i,idx]).abs().max())
            vd=float((v[i,idx]-edited[2][i,idx]).abs().max())
            rec.append(dict(offset=row["offset"],mention_slots=idx,key_max_delta=kd,value_max_delta=vd,
                original_selected=original_ids[i].tolist(),edited_selected=edited_ids[i].tolist()))
        out[study]=rec
    print(json.dumps(out,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("book",choices=list(r.NAMES))
    for arg in ("text","base","prior"):
        p.add_argument(arg,type=Path)
    main(p.parse_args())
