"""Controlled binary remote memory: write at a four-token boundary, swap KV at readout."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import torch

from looped_photon_v05_recgen_cache import KV
from looped_photon_v07_char_lm import VOCAB
from looped_photon_v07_model import slots, differentiable_step
from looped_photon_v08_boundary_bridge import BoundaryBridge


def paired(n,seed,source,delays,ids):
    g=torch.Generator().manual_seed(seed)
    filler=torch.tensor([i for i,c in enumerate(VOCAB) if c in "bcdfghijklmnopqrstuvw " and i not in ids])
    shared=filler[torch.randint(len(filler),(n,12+4*max(delays)),generator=g)]
    x=shared.repeat(2,1)
    x[:n,8+source]=ids[0]
    x[n:,8+source]=ids[1]
    assert (x[:n]!=x[n:]).sum().item()==n
    y=torch.cat((torch.zeros(n),torch.ones(n))).double()
    return x,y


def swap(v):
    return v.roll(v.size(0)//2,dims=0)


def paired_diff(v):
    return float((v-swap(v)).abs().max())


def ridge_fit(x,y):
    x=x.double()
    mean=x.mean(0)
    scale=x.std(0,unbiased=False).clamp_min(1e-6)
    f=(x-mean)/scale
    f=torch.cat((f,torch.ones(f.size(0),1,dtype=f.dtype)),dim=1)
    w=torch.linalg.solve(f.T@f+1e-2*torch.eye(f.size(1),dtype=f.dtype),f.T@(2*y-1))
    return lambda z: ((z.double()-mean)/scale)@w[:-1]+w[-1]


def scores(a,y):
    signed=(2*y-1)*a
    n=y.numel()//2
    return dict(accuracy=float((signed.gt(0).double()+.5*signed.eq(0)).mean()),
                both_pair_members_correct=float((signed[:n].gt(0)&signed[n:].gt(0)).double().mean()),
                mean_signed_margin=float(signed.mean()),
                mean_donor_minus_recipient_margin=float((a[n:]-a[:n]).mean()))


@torch.no_grad()
def collect(m,x,source,delays,ids,oracle):
    s=m.prefill(x[:,:8])
    first_slot=slots(s)
    assert first_slot==2
    for j in range(8,12):
        d=m.predict(s)
        if j==11 and oracle:
            fine=m.hierarchy(m.embed(x[:,:12]),m.depth)["fine_states"][:,-m.core.chunk2:]
            s=m.accept(s,replace(d,bottleneck=fine),x[:,j:j+1])
            # Only the intervened cache is kept; do not install an oracle local state.
            s=replace(s,fine=d.bottleneck[:,-1:])
        else:
            s=m.accept(s,d,x[:,j:j+1])
    assert slots(s)==first_slot+1 and torch.equal(s.kv.k[:,:,:first_slot],swap(s.kv.k[:,:,:first_slot]))
    written=torch.cat((s.kv.k[:,:,first_slot,:].flatten(1),s.kv.v[:,:,first_slot,:].flatten(1)),dim=-1)
    immediate=paired_diff(written)
    if source==3 and not oracle:
        assert immediate==0
    out={}
    for b in range(1,max(delays)+1):
        for j in range(8+4*b,12+4*b):
            s=m.accept(s,m.predict(s),x[:,j:j+1])
        if b not in delays:
            continue
        assert slots(s)==first_slot+1+b and s.pending.numel()==0
        assert torch.equal(s.previous,swap(s.previous))
        assert torch.equal(written,torch.cat((s.kv.k[:,:,first_slot,:].flatten(1),
                                              s.kv.v[:,:,first_slot,:].flatten(1)),dim=-1))
        # Equalize fine within each pair; the stream no longer has label-bearing
        # recent raw IDs. For nonempty KV the predictor does not read s.top.
        natural=m.predict(s)
        t=replace(s,fine=(s.fine+swap(s.fine))*.5)
        assert torch.equal(t.fine,swap(t.fine))
        d=m.predict(t)
        scratch=m.embed.weight.new_zeros(x.size(0),2*m.group,m.core.d0)
        scratch[:,:m.group]=m.embed(t.previous)
        q=m.hierarchy(scratch,m.depth)["coarse_summaries"][:,-1:]
        top,_=differentiable_step(m.core.coarse_encoder,q,t.kv)
        other=m.predict(replace(t,kv=KV(swap(t.kv.k),swap(t.kv.v))))
        assert torch.allclose(other.token_hidden,swap(d.token_hidden),atol=1e-6,rtol=0)
        assert torch.allclose(other.logits,swap(d.logits),atol=1e-6,rtol=0)
        k,v=t.kv.k.clone(),t.kv.v.clone()
        k[:,:,first_slot,:]=swap(t.kv.k[:,:,first_slot,:])
        v[:,:,first_slot,:]=swap(t.kv.v[:,:,first_slot,:])
        source_only=m.predict(replace(t,kv=KV(k,v)))
        pooled=torch.cat((t.kv.k.mean(dim=2).flatten(1),t.kv.v.mean(dim=2).flatten(1)),1)
        logits=d.logits[:,0]
        nlog=natural.logits[:,0]
        out[b]=dict(source_slot=written,pooled=pooled,downstream=d.token_hidden[:,0],
                    donated=other.token_hidden[:,0],source_flip=source_only.token_hidden[:,0],
                    f2=top[:,0],g2=d.bottleneck.flatten(1),
                    lm=logits[:,ids[1]]-logits[:,ids[0]],native_lm=nlog[:,ids[1]]-nlog[:,ids[0]],
                    max_downstream_delta=paired_diff(d.token_hidden),
                    max_ln_logits_delta=paired_diff(logits),
                    later_slot_delta=max(paired_diff(t.kv.k[:,:,first_slot+1:,:]),
                                         paired_diff(t.kv.v[:,:,first_slot+1:,:])))
    return immediate,out


def main(a):
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    d=torch.load(a.weights,weights_only=True,map_location="cpu")
    assert d["alphabet"]==VOCAB and d["arm"]=="B"
    m=BoundaryBridge(**d["config"]).eval()
    m.load_state_dict(d["state_dict"],strict=True)
    if a.check_precision:
        return precision_probe(m)
    delays=(1,4,16)
    results=[]
    for chars in ("az","ex"):
        ids=[VOCAB.index(c) for c in chars]
        for source in (1,3):
            tr,y=paired(256,1297,source,delays,ids)
            te,yt=paired(128,8971,source,delays,ids)
            assert not set(map(tuple,tr.tolist()))&set(map(tuple,te.tolist()))
            # Sanity check the paired task and classifier with the known raw source.
            raw=lambda x:torch.nn.functional.one_hot(x[:,8+source],len(VOCAB))
            assert scores(ridge_fit(raw(tr),y)(raw(te)),yt)["accuracy"]==1
            for mode in ("native","reencode"):
                _,A=collect(m,tr,source,delays,ids,mode=="reencode")
                delta,B=collect(m,te,source,delays,ids,mode=="reencode")
                cases=[]
                for lag in delays:
                    q,w=A[lag],B[lag]
                    rd={k:ridge_fit(q[k],y) for k in ("source_slot","pooled","downstream")}
                    predicted=rd["downstream"](w["downstream"])
                    before_after={}
                    for key in ("f2","g2","downstream"):
                        f,g=q[key],w[key]
                        center=lambda z:(z-swap(z))*.5
                        ratio=float(center(g).square().mean().sqrt()/g.std(dim=0,unbiased=False).square().mean().sqrt())
                        before_after[key]=dict(absolute_accuracy=scores(ridge_fit(f,y)(g),yt)["accuracy"],
                            pair_centered_accuracy=scores(ridge_fit(center(f),y)(center(g)),yt)["accuracy"],
                            signal_rms_over_across_prompt_rms=ratio)

                    donated=rd["downstream"](w["donated"])
                    assert torch.allclose(donated,swap(predicted),atol=1e-4,rtol=0)
                    cases.append(dict(lag_blocks=lag,source_slot_max_delta=delta,
                        later_slots_max_delta=w["later_slot_delta"],
                        downstream_max_delta=w["max_downstream_delta"],
                        lm_max_logit_delta=w["max_ln_logits_delta"],
                        stages=before_after,direct_known_source_control=1.,
                        original_lm_head=scores(w["native_lm"],yt),
                        kv_isolated_lm_head=scores(w["lm"],yt),
                        source_slot_probe=scores(rd["source_slot"](w["source_slot"]),yt),
                        pooled_kv_probe=scores(rd["pooled"](w["pooled"]),yt),
                        downstream_probe=scores(predicted,yt),
                        downstream_full_swap_donor=scores(donated,1-yt),
                        downstream_source_slot_swap_donor=scores(rd["downstream"](w["source_flip"]),1-yt)))
                results.append(dict(chars=chars,zero_based_source_position=source,write_mode=mode,cases=cases))
    print(json.dumps(dict(checkpoint_sha256=hashlib.sha256(a.weights.read_bytes()).hexdigest(),
                          torch_version=torch.__version__,train_pairs=256,test_pairs=128,results=results),indent=2))


@torch.no_grad()
def precision_probe(m):
    ids=[VOCAB.index(c) for c in "az"]
    x,_=paired(32,8971,3,(4,),ids)
    out=[]
    for dtype in (torch.float32,torch.float64):
        m=m.to(dtype)
        for oracle in (False,True):
            delta,t=collect(m,x,3,(4,),ids,oracle)
            out.append(dict(dtype=str(dtype),oracle=oracle,source_slot_max_delta=delta,
                            later_slots_max_delta=t[4]["later_slot_delta"],
                            downstream_max_delta=t[4]["max_downstream_delta"]))
    print(json.dumps(out,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("weights",type=Path)
    p.add_argument("--check-precision",action="store_true")
    main(p.parse_args())
