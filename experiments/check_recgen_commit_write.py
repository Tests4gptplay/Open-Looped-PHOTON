"""Executable accept-time writer contract on the published B checkpoints."""
import argparse
from dataclasses import replace
import json

import torch

from looped_photon_v08_boundary_bridge import BoundaryBridge
from looped_photon_v07_model import slots
from recgen_commit_write import CommitWriteBridge


@torch.no_grad()
def audit(model,alphabet):
    assert model.group==4
    def tokens(s):
        return torch.tensor([[alphabet.index(c) for c in s]])
    # Two complete accepted groups plus a three-character provisional group.
    x=tokens("alice found")
    assert x.size(1)==11
    s=BoundaryBridge.prefill(model,x[:,:0]);complete=0
    for j,t in enumerate(x.split(1,1)):
        d=model.predict(s)
        before=(s.kv.k.clone(),s.kv.v.clone()) if s.kv is not None else None
        _=model.predict(s,depth=3)
        if before is not None:
            assert torch.equal(s.kv.k,before[0]) and torch.equal(s.kv.v,before[1])
        try:
            model.accept(replace(s),d,t)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted a stale decision")
        out=model.accept(s,d,t)
        change=int((j+1)%4==0)
        assert slots(out)==slots(s)+change and out.commits==s.commits+change
        if not change:
            assert out.kv is s.kv
        elif before is not None:
            assert torch.equal(out.kv.k[:,:,:-1],before[0]) and torch.equal(out.kv.v[:,:,:-1],before[1])
        complete+=change;s=out
    assert complete==2 and s.pending.size(1)==3
    p=model.prefill(x)
    assert p.commits==s.commits and torch.equal(p.kv.k,s.kv.k) and torch.equal(p.kv.v,s.kv.v)
    assert torch.equal(p.previous,s.previous) and torch.equal(p.pending,s.pending)
    d=model.predict(s)
    a=model.accept(s,d,tokens("a"));z=model.accept(s,d,tokens("z"))
    delta_k=float((a.kv.k-z.kv.k).abs().max());delta_v=float((a.kv.v-z.kv.v).abs().max())
    assert torch.equal(a.kv.k[:,:,:-1],s.kv.k) and torch.equal(z.kv.k[:,:,:-1],s.kv.k)
    assert torch.equal(a.kv.v[:,:,:-1],s.kv.v) and torch.equal(z.kv.v[:,:,:-1],s.kv.v)
    if model.policy=="native":
        assert delta_k==delta_v==0.
    elif model.policy=="tail":
        assert delta_k==0. and delta_v>0.
    else:
        assert max(delta_k,delta_v)>0.
    y,l,end,trace=model.generate(x,16)
    l2,end2=model.score(x,y)
    assert torch.equal(l,l2) and torch.equal(end.kv.k,end2.kv.k) and torch.equal(end.kv.v,end2.kv.v)
    assert end.commits-s.commits==4
    # Nonselected future suffix must not alter any logits already prepared.
    alt=y.clone();alt[:,5:]=(alt[:,5:]+1)%len(alphabet)
    out,_=model.score(x,alt);assert torch.equal(out[:,:6],l[:,:6])
    return dict(policy=model.policy,commits_after_prefill=s.commits,
                generated_commits=end.commits-s.commits,tail_key_delta=delta_k,tail_value_delta=delta_v,
                old_slots_immutable=True,stale_rejected=True,predict_is_read_only=True,
                causal_prefix_delta=0.,replay_delta=0.,trace=trace)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("checkpoint")
    a=p.parse_args()
    torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    c=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
    assert c["arm"]=="B"
    out=[]
    for policy in ("native","blend","tail","blend-tail"):
        m=CommitWriteBridge(policy=policy,**c["config"]).eval()
        m.load_state_dict(c["state_dict"],strict=True)
        out.append(audit(m,c["alphabet"]))
    print(json.dumps(out,indent=2,allow_nan=False))
