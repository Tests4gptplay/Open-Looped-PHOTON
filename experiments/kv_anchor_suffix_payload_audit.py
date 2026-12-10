"""Audit a fixed identical cue/offset input while replacing only addressed KV."""
import argparse, json
from pathlib import Path
import torch
from kv_anchor_suffix_tune import choose, capture, model
from kv_natural_prefix_optin import open_read


@torch.no_grad()
def compare(head,f):
    q,kv,y=f
    pair_count=len(q)//2
    both=torch.arange(len(q))^1
    assert torch.equal(q,q[both]),"audit requires identical visible cue and offset"
    out=head(q,kv)
    swapped=head(q,kv[both])
    assert torch.allclose(swapped,out[both],atol=2e-5,rtol=0)
    exact=lambda p,t:((p.argmax(-1)==t)|(t==-100)).all(-1)
    right=exact(out,y)
    follow=exact(swapped,y[both])
    fixed=exact(swapped,y)
    changed=((out-swapped).abs().amax((1,2))>1e-5)
    return dict(pairs=pair_count,exact_both=float(right.view(-1,2).all(1).float().mean()),
                follows_swapped_both=float(follow.view(-1,2).all(1).float().mean()),
                original_value_after_swap=float(fixed.float().mean()),
                both_logits_move=float(changed.view(-1,2).all(1).float().mean()))


def main(a):
    torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    a.smoke=False
    train,held=choose(a)
    m=model(a)
    heads={"old":open_read(a.head)[0],"tuned":open_read(a.tuned)[0]}
    panels={k:[x for x in v if x["source"][0][1]==x["source"][1][1]] for k,v in held.items()}
    data={"fit":train}
    for book in ("frankenstein","sherlock"):
        data[book]=[u for k,v in panels.items() if k.startswith(book+"/") for u in v]
    saved=torch.load(a.cache,map_location="cpu",weights_only=True)["features"]
    r=torch.arange(len(saved[0])); paired=r^1
    keep=(saved[0]==saved[0][paired]).all(1)
    fit=tuple(a[keep] for a in saved)
    assert len(fit[0])>=32
    allf={"fit":fit,**{k:capture(m,v) for k,v in data.items() if k!="fit"}}
    report={k:{name:compare(h,f) for name,h in heads.items()} for k,f in allf.items()}
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("alice","training","frank","sherlock","base","head","tuned","cache"):p.add_argument(k,type=Path)
    for k in ("training","frank","sherlock"):p.add_argument("--"+k+"-sha",required=True)
    main(p.parse_args())
