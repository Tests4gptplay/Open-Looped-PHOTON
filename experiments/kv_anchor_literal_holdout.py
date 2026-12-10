"""No-fit held direct absolute-character slot inverse check."""
import argparse, json
from pathlib import Path
import torch
from kv_anchor_suffix_slots import Tokens,capture
from kv_anchor_suffix_tune import novel
from kv_natural_prefix_address import model
from kv_native_stream_readout import windows


@torch.no_grad()
def main(a):
    torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    m=model(a)
    ck=torch.load(a.slot_checkpoint,weights_only=True,map_location="cpu")
    assert ck["format"]=="anchor-absolute-slot-v1" and ck["seed"]==1501
    h=Tokens(ck["slot_dim"]).eval()
    h.load_state_dict({k[6:]:v for k,v in ck["state_dict"].items() if k.startswith("slots.")},strict=True)
    out={}
    for j,(name,path,pin) in enumerate((("dracula",a.dracula,a.dracula_sha),("time_machine",a.time,a.time_sha))):
        # Different independent windows, same held novels; no fitting.
        x,y=capture(m,windows(novel(path,pin),96,128,673423+13*j))
        asym=(h(x).argmax(2)==y).float()
        out[name]=dict(pair_windows=len(x),per_position=asym.mean(0).tolist(),
                       all_eight=float(asym.prod(1).mean()),token_accuracy=float(asym.mean()))
    print(json.dumps(out,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("dracula","time","base","slot_checkpoint"):p.add_argument(k,type=Path)
    for k in ("dracula","time"):p.add_argument("--"+k+"-sha",required=True)
    main(p.parse_args())
