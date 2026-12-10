"""Causal triangular fixed-point variant of v0.4; CPU research only."""
import copy
import json
import math
import platform
import sys

import torch
from torch import nn
from torch.nn import functional as F

from looped_photon_hierarchy_chain_v04 import ChainState, LoopedPhotonHierarchyPrototype


def pair(state):
    return state.fine_feedback, state.coarse_feedback


def diff(a,b):
    return max(float((x-y).abs().max()) for x,y in zip(pair(a),pair(b)))


def proposal(model, x, state):
    # Keep exactly the original PHOTON chain and feedback projections.
    # Reconstruct raw proposals without subtracting the accumulators in FP32.
    _, aux = model.hierarchy_step(x, state)
    df = aux["mismatch_fine"] + model.chunker1(aux["mismatch_token"])
    dc = model.chunker2(aux["mismatch_fine"])
    return (torch.tanh(model.fine_feedback_gate) * model.fine_feedback_proj(df),
            torch.tanh(model.coarse_feedback_gate) * model.coarse_feedback_proj(dc)), aux


def iteration(model, x, state, rho):
    if not 0 <= rho < 1:
        raise ValueError("rho must be in [0,1)")
    p, aux = proposal(model,x,state)
    f,c = (rho*old + (1-rho)*new for old,new in zip(pair(state),p))
    return ChainState(f,c,state.round_index+1), aux


def forward(model,x,depth,rho):
    if rho is None:
        return model(x,depth)
    state=model.initial_chain_state(x)
    for _ in range(depth):
        state,aux=iteration(model,x,state,rho)
    return model.lm_head(aux["token_reconstruction"])


def ranks(model, x):
    # 1-based fine-chunk completion time. A coarse group ends at its last fine chunk.
    n=x.shape[1]//model.chunk1
    return torch.arange(1,n+1), torch.arange(model.chunk2,n+1,model.chunk2)


@torch.no_grad()
def ascending_solution(model,x):
    state=model.initial_chain_state(x)
    rf,rc=ranks(model,x)
    for r in rf:
        p,_=proposal(model,x,state)
        state=ChainState(torch.where((rf==r)[None,:,None],p[0],state.fine_feedback),
                         torch.where((rc==r)[None,:,None],p[1],state.coarse_feedback))
    return state


@torch.no_grad()
def test_fixed_point(model,x,seed,rho=0.5, check_structure=True):
    g=torch.Generator().manual_seed(seed+91)
    model.eval()
    zero=model.initial_chain_state(x)
    starts=[zero]+[ChainState(*(sign*10*torch.randn(t.shape,generator=g) for t in pair(zero)))
                   for sign in (-1,1)]
    exact=ascending_solution(model,x)
    exact_updated,_=iteration(model,x,exact,rho)
    exact_residual=diff(exact,exact_updated)
    assert exact_residual<1e-5
    rf,rc=ranks(model,x)
    forbidden=allowed=0.
    if check_structure:
        # Vary one rank at a time, protect all earlier ranks AND same rank.
        signal, _=proposal(model,x,starts[1])
        for r in rf:
            pert=ChainState(*(t+((rr==r)[None,:,None]*torch.randn(t.shape,generator=g)*5)
                             for t,rr in zip(pair(starts[1]),(rf,rc))))
            changed,_=proposal(model,x,pert)
            for a,b,rr in zip(signal,changed,(rf,rc)):
                d=(a-b).abs()
                if (rr<=r).any(): forbidden=max(forbidden,float(d[:,rr<=r].max()))
                if (rr>r).any(): allowed=max(allowed,float(d[:,rr>r].max()))
        assert forbidden<1e-6 and allowed>1e-5
    snapshots={}
    for n in range(1,65):
        starts=[iteration(model,x,s,rho)[0] for s in starts]
        assert all(torch.isfinite(t).all() for s in starts for t in pair(s))
        if n in (1,2,4,8,16,32,64):
            snapshots[n]={"different_start_max":max(diff(starts[0],s) for s in starts),
                          "reference_max":max(diff(exact,s) for s in starts),
                          "residual_max":max(diff(iteration(model,x,s,rho)[0],s) for s in starts)}
    assert max(snapshots[64].values())<1e-5
    # Negative control: a different observation must not be erased.
    _,aux=proposal(model,x,exact)
    logits=model.lm_head(aux["token_reconstruction"])
    x2=x.clone()
    x2[:,x.shape[1]//2:]+=torch.randn(x2[:,x.shape[1]//2:].shape,generator=g)
    exact2=ascending_solution(model,x2)
    _,aux2=proposal(model,x2,exact2)
    logits2=model.lm_head(aux2["token_reconstruction"])
    same_prefix=float((logits[:,:x.shape[1]//2+1]-logits2[:,:x.shape[1]//2+1]).abs().max())
    later=float((logits[:,x.shape[1]//2+1:]-logits2[:,x.shape[1]//2+1:]).abs().max())
    assert same_prefix<1e-5 and later>1e-4 and diff(exact,exact2)>1e-5
    assert torch.equal(forward(model,x,1,rho),model(x,1))
    return dict(seed=seed,length=x.shape[1],rho=rho,reference_residual=exact_residual,
                forbidden_proposal_change=forbidden if check_structure else None,
                allowed_proposal_change=allowed if check_structure else None,
                different_input_state_delta=diff(exact,exact2),
                protected_prefix_logit_delta=same_prefix,
                different_input_later_logit_delta=later,snapshots=snapshots)


def synthetic_batch(n,length,seed):
    g=torch.Generator().manual_seed(seed)
    ids=torch.randint(11,(n,length),generator=g)
    for i in range(4,length):
        ids[:,i]=(ids[:,i-1]+1)%11
    return ids


def fit_pair(seed, checkpoint_dir=None):
    torch.manual_seed(seed)
    base=LoopedPhotonHierarchyPrototype(vocab=11)
    initial_embedding=nn.Embedding(11,base.d0)
    tr=synthetic_batch(256,16,4401)
    te=synthetic_batch(64,16,1181)
    seen={tuple(row) for row in tr[:,:4].tolist()}
    te=te[[tuple(row) not in seen for row in te[:,:4].tolist()]]
    rows=[]
    for rho in (None,0.5):
        model=copy.deepcopy(base)
        embedding=copy.deepcopy(initial_embedding)
        opt=torch.optim.AdamW([*model.parameters(),*embedding.parameters()],lr=0.003)
        g=torch.Generator().manual_seed(913+seed)
        def metrics(ids,depth):
            logits=forward(model,embedding(ids),depth,rho)[:,4:]
            y=ids[:,4:]
            return F.cross_entropy(logits.flatten(0,1),y.flatten()), (logits.argmax(-1)==y).float().mean()
        with torch.no_grad():
            initial=[float(v) for v in metrics(te,3)]
        for _ in range(160):
            b=tr[torch.randint(len(tr),(24,),generator=g)]
            loss,_=metrics(b,3)
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            final={d:[float(v) for v in metrics(te,d)] for d in (1,2,3,4,8,16,32,64)}
            fixed=(test_fixed_point(model,embedding(te[:1]),seed,rho,False) if rho is not None else None)
        if checkpoint_dir is not None and rho is not None:
            checkpoint_dir.mkdir(parents=True,exist_ok=True)
            torch.save({"model":model.state_dict(),"embedding":embedding.state_dict(),
                        "vocab":11,"rho":rho,"fit_depth":3,"seed":seed},
                       checkpoint_dir / f"v06-convergent-seed{seed}.pt")
        rows.append(dict(seed=seed,rho=rho,initial=initial,fit_steps=160,fit_depth=3,
                         heldout_sequences=len(te),final_ce_accuracy=final,trained_fixed_point=fixed))
        print("fit",seed,rho,final[3],file=sys.stderr,flush=True)
    return rows


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    seeds=(11,37,89)
    random=[]
    for seed in seeds:
        torch.manual_seed(seed)
        model=LoopedPhotonHierarchyPrototype().eval()
        for length in (16,64,128):
            random.append(test_fixed_point(model,torch.randn(1,length,model.d0),seed))
            print("fixed point",seed,length,file=sys.stderr,flush=True)
    print(json.dumps(dict(python=platform.python_version(),torch=torch.__version__,device="cpu",
                          rho=0.5,random=random,train=[r for s in seeds for r in fit_pair(s)]),
                     indent=2,allow_nan=False))
