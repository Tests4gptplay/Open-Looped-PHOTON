"""Explicit C + trained literal inverse research entry; ordinary C stays writer-only."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from generate import normal
from kv_anchor_suffix_slots import Read, Tokens
from kv_native_stream_readout import VOCAB
from kv_natural_prefix_address import CTX, LET
from kv_natural_prefix_optin import open_read
from kv_prefix_anchor import QUERY, step
from looped_photon_v08_c import load_arm


def open_literal(path, prior_path):
    d=torch.load(path,map_location="cpu",weights_only=True)
    if d["format"]!="anchor-literal-slot-inverse-v1":
        raise ValueError("expected a literal-inverse export")
    if hashlib.sha256(prior_path.read_bytes()).hexdigest()!=d["parent_sha256"]:
        raise ValueError("incorrect frozen prior for literal inverse")
    prior,_=open_read(prior_path)
    token=Tokens(d["d"]).eval()
    token.load_state_dict(d["state_dict"],strict=True)
    return Read(prior,token).eval().requires_grad_(False)


@torch.no_grad()
def main(a):
    torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    suffix=" "+normal(a.query,VOCAB).strip()
    if not QUERY.fullmatch(suffix):
        raise ValueError("provide an explicit, supported after/following anchor query")
    history=normal(a.history.read_text(encoding="utf-8"),VOCAB)
    pref=(history+suffix)[-CTX:]
    writer=load_arm("C")
    reader=open_literal(a.inverse,a.prior)
    ans=step(writer,reader,[pref])
    ix,why=ans["selected"][0]
    active=bool(ans["active"][0])
    word=None;ended=False
    if active:
        token=ans["word"][0].argmax(1).tolist()
        if 26 in token:
            word="".join(LET[k] for k in token[:token.index(26)]);ended=True
        else:
            word="".join(LET[k] for k in token)
    print(json.dumps(dict(version="v0.8-C",applied=active,reason=why,
          candidate_slot=ix[0] if ix else None,decoded_suffix=word,ended=ended),ensure_ascii=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("prior","inverse","history"):p.add_argument(k,type=Path)
    p.add_argument("--query",required=True)
    main(p.parse_args())
