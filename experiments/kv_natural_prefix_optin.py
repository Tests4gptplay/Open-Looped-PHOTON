"""Experimental single-step autocomplete at the tested natural prefix boundary."""
import argparse
import json
from pathlib import Path
import re
from types import SimpleNamespace

import torch

from generate import normal
from kv_native_stream_readout import VOCAB
from kv_natural_prefix_address import CTX, Read, capture, decide, model, observations, route


def open_read(path):
    data=torch.load(path,map_location="cpu",weights_only=True)
    if data["format"]!="cue-natural-v1":
        raise ValueError("expected natural-prefix readout")
    head=Read(data["dim"]).eval().requires_grad_(False)
    head.load_state_dict(data["state_dict"],strict=True)
    return head,data


@torch.no_grad()
def next_probs(m,head,prefix,*,threshold,support,alpha):
    """The target suffix is not an input. Return probabilities and route diagnostics."""
    if len(prefix)!=CTX or not all(c in VOCAB for c in prefix):
        raise ValueError(f"expected exactly {CTX} normalized accepted characters")
    hit,reason=route(prefix)
    c=re.search(r"(?:^|[^a-z])([a-z]{2,3})$",prefix)
    row=(0,prefix,"",len(c[1]) if c is not None else 2,hit,reason)
    f=capture(m,[row])
    obs,_=observations(head,f,[row])
    out,on=decide(obs,threshold,support,alpha)
    assert torch.isclose(out.sum(),torch.tensor(1.),atol=1e-6,rtol=0)
    return out[0],dict(applied=bool(on[0]),reason=reason,candidate_slot=hit[0] if hit is not None else None,
                       confidence=float(obs["confidence"][0]),base=obs["base"][0])


def main(args):
    torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    t=normal(args.prompt_file.read_text(encoding="utf-8"),VOCAB)
    m=model(SimpleNamespace(base=args.base))
    head,_=open_read(args.readout)
    opts=dict(threshold=0.,support=0.,alpha=.009)
    q,meta=next_probs(m,head,t[-CTX:],**opts)
    meta.pop("base")
    values,inds=q.topk(5)
    print(json.dumps(dict(top=[dict(char=VOCAB[int(i)],prob=float(v)) for v,i in zip(values,inds)],**meta),ensure_ascii=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for label in ("base","readout","prompt_file"):p.add_argument(label,type=Path)
    main(p.parse_args())
