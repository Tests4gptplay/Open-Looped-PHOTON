"""Named v0.8-C baseline: the accepted-blend KV writer, without an extra reader."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from generate import normal
from kv_full_value_localize import Writer
from kv_native_stream_readout import VOCAB, encode
from kv_top2_width import load_export

BASE_FILE=Path(__file__).resolve().parents[1]/"checkpoints/natural-top2-width/natural-top2-16-1501.pt"
BASE_SHA="78445346339fb1893acedf064dd8ecdeb4ad23d45f01c231af5a1932eba70244"


class C(Writer):
    """Version C changes the accepted write, not the pretrained tensors or CLI default."""
    def __init__(self):
        super().__init__("blend")


def backbone_weights(path):
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if digest!=BASE_SHA:
        raise ValueError("v0.8-C baseline expects the pinned shared large B weights")
    source=load_export(path)
    return {k:t for k,t in source.state_dict().items() if not k.startswith("extra.")}


def load_arm(arm,path=BASE_FILE):
    if arm not in ("B","C"):
        raise ValueError("expected B or C")
    m=(C() if arm=="C" else Writer("native")).eval().requires_grad_(False)
    m.load_state_dict(backbone_weights(path),strict=True)
    return m


def eqkv(a,b):
    return torch.equal(a.kv.k,b.kv.k) and torch.equal(a.kv.v,b.kv.v)


@torch.no_grad()
def check(path):
    b=load_arm("B",path); c=load_arm("C",path)
    prior=Writer("blend").eval().requires_grad_(False)
    prior.load_state_dict(backbone_weights(path),strict=True)
    w=b.state_dict()
    assert set(w)==set(c.state_dict()) and all(torch.equal(x,c.state_dict()[k]) for k,x in w.items())
    terminal={}
    parity=[]
    for n in (15,31,63,127):
        sample=encode([("alice went into the empty room. "*5)[:n]])
        for name,m in (("B",b),("C",c)):
            s=m.prefill(sample);d=m.predict(s)
            one=m.accept(s,d,encode(["a"]))
            two=m.accept(s,d,encode(["t"]))
            assert one.commits==two.commits==s.commits+1
            assert not torch.equal(one.previous,two.previous)
            # A final-character choice can enter the new slot only; never edit prior cache.
            for end in (one,two):
                assert torch.equal(end.kv.k[:,:,:-1],s.kv.k) and torch.equal(end.kv.v[:,:,:-1],s.kv.v)
            same=eqkv(one,two)
            assert same==(name=="B")
            terminal[f"{name}/{n}"]=same
        ca=c.prefill(sample);pr=prior.prefill(sample)
        assert eqkv(ca,pr) and torch.equal(c.predict(ca).logits,prior.predict(pr).logits)
        y,l,end,_=c.generate(sample,9)
        rr,last=c.score(sample,y)
        assert torch.equal(l,rr) and eqkv(end,last)
        changed=y.clone();changed[:,1:]=(changed[:,1:]+1)%len(VOCAB)
        test,_=c.score(sample,changed)
        assert torch.equal(l[:,:2],test[:,:2])
        parity.append(n)
    return dict(version="v0.8-C",checkpoint_sha256=BASE_SHA,
                params=sum(p.numel() for p in c.parameters()),shared_tensors=len(w),
                identical_shared_tensors=True,final_edit_unchanged_kv=terminal,
                identical_to_prior_experimental_writer=parity,
                accepted_replay_exact=True,future_causal=True,older_slots_never_rewritten=True)


@torch.no_grad()
def main(a):
    torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    if a.self_check:
        print(json.dumps(check(a.weights),indent=2));return
    if a.prompt is None:
        raise ValueError("provide a prompt file or use --self-check")
    prompt=normal(a.prompt.read_text(encoding="utf-8"),VOCAB)
    m=load_arm(a.arm,a.weights)
    y,_,s,_=m.generate(encode([prompt]),a.new_chars)
    print(json.dumps(dict(arm=a.arm,text="".join(VOCAB[j] for j in y[0].tolist()),commits=s.commits),ensure_ascii=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--weights",type=Path,default=BASE_FILE)
    p.add_argument("--arm",choices=("B","C"),default="C")
    p.add_argument("--prompt",type=Path);p.add_argument("--new-chars",type=int,default=32)
    p.add_argument("--self-check",action="store_true")
    main(p.parse_args())
