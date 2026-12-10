"""Run the four-way accepted-write comparison on the locked oracle-probe split."""
import argparse
import json
from pathlib import Path
import sys

import torch

from recgen_commit_write import CommitWriteBridge
import kv_oracle_slot_probe as e


class Probe(e.e.StreamingReadout,CommitWriteBridge):
    pass


def main(a):
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    checkpoint=torch.load(a.base,weights_only=True,map_location="cpu")
    net=Probe(policy=a.policy,**checkpoint["config"]).eval()
    net.load_state_dict(checkpoint["state_dict"],strict=True)
    net.requires_grad_(False)
    assert checkpoint["alphabet"]==e.e.VOCAB
    train,test=(e.e.alice if a.book=="alice" else e.e.oz)(a.text)
    tr=e.e.windows(train,256,128,71318)
    te=e.e.windows(test,128,128,71461,exclude=train)
    out=[]
    for phase,position in e.PHASES.items():
        print(a.book,a.policy,phase,"capture",file=sys.stderr,flush=True)
        f=e.capture(net,e.examples(tr,position,150781,False))
        g=e.capture(net,e.examples(te,position,160147,True))
        probe=[]
        for seed in e.e.SEEDS:
            r=e.evaluate(e.train(f,seed),g)
            probe.append(dict(seed=seed,**r))
            print(a.book,a.policy,phase,seed,r["metrics"]["oracle"]["both"],
                  r["metrics"]["top1"]["both"],r["route"]["oracle_exact_equal_pairs"],file=sys.stderr,flush=True)
        out.append(dict(phase=phase,runs=probe))
    print(json.dumps(dict(book=a.book,policy=a.policy,train_pairs_per_phase=len(tr),
                          test_pairs_per_phase=len(te),outcomes=out),indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("book",choices=("alice","oz"))
    p.add_argument("text",type=Path)
    p.add_argument("base",type=Path)
    p.add_argument("policy",choices=("native","blend","tail","blend-tail"))
    main(p.parse_args())
