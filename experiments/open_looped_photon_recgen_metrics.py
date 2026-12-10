"""Measure KV growth, incremental equivalence and a bounded RecGen state probe."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from looped_photon_v08_boundary_bridge import BoundaryBridge
from looped_photon_v07_model import slots
from looped_photon_v07_char_lm import VOCAB, encode
from looped_photon_v08_oz_replication import oz, DIGEST


def rel(x,y):
    return float((x-y).norm() / y.norm().clamp_min(1e-12))


@torch.no_grad()
def run(path,weights):
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    _,text=oz(path)
    d=torch.load(weights,weights_only=True,map_location="cpu")
    assert d["arm"]=="B" and d["alphabet"]==VOCAB
    m=BoundaryBridge(**d["config"]).eval()
    m.load_state_dict(d["state_dict"],strict=True)
    rows=[]
    for n in (64,256,2048):
        ids=encode([text[100:100+n]])
        s=m.prefill(ids)
        summaries=m.hierarchy(m.embed(ids),m.depth)["coarse_summaries"]
        err=float((m.core.coarse_encoder(summaries)[:,-1:]-s.top).abs().max())
        before=sum(t.numel()*t.element_size() for t in (s.kv.k,s.kv.v))
        maxerr=err
        meta=[]
        obs=ids
        for _ in range(16):
            prev=s
            dec=m.predict(s)
            tok=dec.logits.argmax(-1)
            s=m.accept(s,dec,tok)
            obs=torch.cat((obs,tok),1)
            if s.commits==prev.commits:
                assert s.kv is prev.kv
                continue
            summary=m.core.chunker2(dec.bottleneck)
            summaries=torch.cat((summaries,summary),1)
            full=m.core.coarse_encoder(summaries)[:,-1:]
            maxerr=max(maxerr,float((full-s.top).abs().max()))
            assert torch.equal(prev.kv.k,s.kv.k[:,:,:-1])
            assert torch.equal(prev.kv.v,s.kv.v[:,:,:-1])
            # Diagnostic alternative at this boundary, not a carried
            # alternate trajectory or an assertion of paper HierGen parity.
            parent=m.hierarchy(m.embed(obs),m.depth)["fine_states"][:,-m.core.chunk2:]
            alt=m.accept(prev,replace(dec,bottleneck=parent),tok)
            p=m.predict(s).logits.log_softmax(-1)
            q=m.predict(alt).logits.log_softmax(-1)
            kl=float(F.kl_div(p,q,log_target=True,reduction="batchmean"))
            meta.append(dict(cosine=float(F.cosine_similarity(dec.bottleneck,parent,dim=-1).mean()),
                             relative_l2=rel(dec.bottleneck,parent),
                             summary_relative_l2=rel(summary,m.core.chunker2(parent)),
                             next_token_kl_reencode_to_recgen=kl,
                             same_argmax=bool(torch.equal(p.argmax(-1),q.argmax(-1)))))
        after=sum(t.numel()*t.element_size() for t in (s.kv.k,s.kv.v))
        assert s.commits==4 and slots(s)==n//4+4 and maxerr<1e-4
        rows.append(dict(prompt_characters=n,generated=16,commits=s.commits,
                         initial_slots=n//4,final_slots=slots(s),persistent_kv_before_bytes=before,
                         persistent_kv_after_bytes=after,top_state_abs_max_vs_same_summaries=maxerr,
                         counterfactual_encoder_bottleneck=meta))
    print(json.dumps(dict(C1=2,C2=2,context_sha256=DIGEST,
                          note="one boundary alternate only; no drift rollout or RSS claim",
                          cases=rows),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("text",type=Path)
    p.add_argument("weights",type=Path)
    a=p.parse_args()
    run(a.text,a.weights)
