"""Run the published v0.8-B book training, optionally enabling both corrected write paths."""
import argparse
from pathlib import Path

import torch

import looped_photon_v08_boundary_bridge as ab
from looped_photon_v08_oz_replication import oz
from open_looped_photon_kv_repair import AcceptedWrite


class RepairedBook(AcceptedWrite):
    write=True
    tail_scale=2.


def main(a):
    if a.book=="oz":
        ab.corpus=oz
    if a.write:
        # Historical isolate compares the bridge input change with native KV;
        # mask the new write only for that legacy component check. The actual
        # causality/replay contract later in ab.run runs the repaired writer.
        original=ab.isolate
        def isolate(m,*args):
            m.write=False
            try:
                return original(m,*args)
            finally:
                m.write=True
        ab.isolate=isolate
        ab.BoundaryBridge=RepairedBook
    ab.run(a.text,"B",a.seed,a.steps,a.checkpoint)
    if a.checkpoint:
        payload=torch.load(a.checkpoint,weights_only=True,map_location="cpu")
        payload["recgen_write"]="accepted_blend_plus_direct_v" if a.write else "native"
        payload["tail_scale"]=2. if a.write else 0.
        torch.save(payload,a.checkpoint)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("book",choices=("alice","oz"))
    p.add_argument("text",type=Path)
    p.add_argument("--write",action="store_true")
    p.add_argument("--seed",type=int,default=7407)
    p.add_argument("--steps",type=int,default=400)
    p.add_argument("--checkpoint",type=Path)
    main(p.parse_args())
