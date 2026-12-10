"""Replay training from the frozen recipe and check released parameter tensors."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import torch

from audit_top2_width import recover_book
from kv_top2_width import freeze, capture, Top2, fit, load_export
from kv_native_stream_readout import alice
from kv_capacity_width import Wide


def verify_tensor_sets(a,b):
    assert set(a)==set(b)
    count=0; maxdiff=0.
    for k,u in a.items():
        v=b[k]
        assert u.shape==v.shape and u.dtype==v.dtype
        delta=float((u-v).abs().max())
        maxdiff=max(maxdiff,delta)
        assert torch.equal(u,v),(k,delta)
        count+=1
    return dict(tensors=count,max_abs_diff=maxdiff)


def main(a):
    torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    root=Path(__file__).resolve().parents[1]
    summary=json.loads((root/"results/top2-width/summary.json").read_text())
    train,_=alice(a.alice)
    loaded={w:load_export(root/f"checkpoints/natural-top2-width/natural-top2-{w}-1501.pt") for w in (16,64)}
    state=loaded[16].state_dict()
    if a.stage=="backbone":
        m,sha=freeze(train)
        assert sha==summary["base_batch_sha256"]
        result=verify_tensor_sets(m.state_dict(),{k:v for k,v in state.items() if not k.startswith("extra.")})
        print(json.dumps(dict(stage="backbone",batch_sha=sha,**result),indent=2))
        return
    m=Wide(2).eval().requires_grad_(False)
    m.load_state_dict({k:v for k,v in state.items() if not k.startswith("extra.")},strict=True)
    pos=[(i,*r,-1) for i,r in enumerate(recover_book(train,summary["sets"]["train_pos"]["ids"],True,""))]
    neg=[(i,*r,-1) for i,r in enumerate(recover_book(train,summary["sets"]["train_neg"]["ids"],False,""))]
    fp=capture(m,pos); print("replayed positive feature capture",file=sys.stderr,flush=True)
    fn=capture(m,neg); print("replayed negative feature capture",file=sys.stderr,flush=True)
    results={}
    for w in (16,64):
        torch.manual_seed(1501)
        net=Top2(fp[0].size(1),fp[1].size(-1),w).eval()
        trace,h=fit(net,fp,fn,pos,neg,1501,400)
        old=summary["runs"][0]["widths"][str(w)]
        assert trace==old["trace"] and h==old["sampling_sha256"]
        results[w]=dict(minibatch_sha=h,trace_exact=True,**verify_tensor_sets(net.state_dict(),loaded[w].extra.state_dict()))
    print(json.dumps(dict(stage="readers",results=results),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("alice",type=Path)
    p.add_argument("stage",choices=("backbone","readers"))
    main(p.parse_args())
