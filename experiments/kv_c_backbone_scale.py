"""Matched freshly initialized narrow/wide C writers for the literal-cache objective."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from kv_capacity_width import Wide
from open_looped_photon_kv_repair import AcceptedWrite
from kv_c_literal_transfer import (
    TEST_N, Decoder, capture_held, evaluate, key_window, pack, training_cases,
)
from kv_bc_matched_reader import state_sha

SEEDS=(11117,11141)
STEPS=480
BATCH=12
CONTEXT=32
WIDTHS={'narrow':2,'wide':4}
HEAD=96


class ScaledC(AcceptedWrite,Wide):
    def __init__(self,width):
        Wide.__init__(self,width)
        self.write=True
        self.reencode=True


def build(root):
    x,p,y=training_cases(root)
    f=[]; locations=[]; labels=[]
    row=torch.arange(len(x))
    for offset, (pos, value) in enumerate(zip(p,y,strict=True)):
        # Preserve the original within-slot alignment while varying how much prefix is committed.
        start=(4*(pos//4-1-((row+offset)%3))).clamp(0,x.shape[1]-CONTEXT)
        index=start[:,None]+torch.arange(CONTEXT)[None,:]
        at=pos-start
        assert ((at>=4)&(at+4+4<=CONTEXT)).all()
        f.append(x.gather(1,index))
        locations.append(at)
        labels.append(value)
    x,loc,y=[torch.cat(q) for q in (f,locations,labels)]
    digest=hashlib.sha256(b''.join(pack(q) for q in (x,loc,y))).hexdigest()
    return x,loc,y,digest


def memory(s):
    return torch.cat([t.transpose(1,2).flatten(2) for t in (s.kv.k,s.kv.v)],2)


def fit(model,head,items,seed,smoke):
    x,loc,y,_=items
    g=torch.Generator().manual_seed(seed+173941)
    opt=torch.optim.AdamW([*model.parameters(),*head.parameters()],lr=.003,weight_decay=.01)
    step_hash=hashlib.sha256(); trace=[]
    start=time.monotonic()
    steps=4 if smoke else STEPS
    for t in range(steps):
        i=torch.randint(len(x),(BATCH,),generator=g)
        step_hash.update(b''.join(z.to_bytes(4,'little') for z in i.tolist()))
        s=model.prefill(x[i])
        assert s.commits==CONTEXT//model.group
        kv=memory(s)
        z=head(key_window(kv,loc[i]))
        loss=F.cross_entropy(z.flatten(0,1),y[i].flatten())
        opt.zero_grad(set_to_none=True);loss.backward()
        norm=torch.nn.utils.clip_grad_norm_([*model.parameters(),*head.parameters()],2.,error_if_nonfinite=True)
        opt.step()
        if t==0 or (t+1)%60==0 or t+1==steps:
            row=[t+1,float(loss.detach()),float((z.argmax(2)==y[i]).all(1).float().mean()),float(norm)]
            trace.append(row);print(row,flush=True,file=__import__('sys').stderr)
    return dict(steps=steps, trace=trace, index_sha=step_hash.hexdigest(), seconds=time.monotonic()-start)


@torch.inference_mode()
def contract(m,example):
    s=m.prefill(example)
    output,z,end,_=m.generate(example,5)
    score,last=m.score(example,output)
    assert torch.equal(z,score) and torch.equal(end.kv.k,last.kv.k) and torch.equal(end.kv.v,last.kv.v)
    alt=example.clone();alt[:,-1]=(alt[:,-1]+1)%m.embed.num_embeddings
    v=m.prefill(alt)
    assert torch.equal(s.kv.k[:,:,:-1],v.kv.k[:,:,:-1]) and torch.equal(s.kv.v[:,:,:-1],v.kv.v[:,:,:-1])
    changes=((s.kv.k[:,:,-1]!=v.kv.k[:,:,-1]).flatten(1).any(1)|
             (s.kv.v[:,:,-1]!=v.kv.v[:,:,-1]).flatten(1).any(1))
    return dict(native_replay_exact=True,earlier_slots_unchanged=True,
        final_slot_reacts=int(changes.sum()),rows=len(example),
        kv_bytes_per_slot_per_example=s.kv.k.numel()*s.kv.k.element_size()*2//(s.commits*len(example)))


def main(a):
    torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    torch.use_deterministic_algorithms(True);torch.manual_seed(a.seed)
    items=build(a.data)
    m=ScaledC(WIDTHS[a.arm])
    h=Decoder(2*m.core.d2*3+4,HEAD)
    initial=state_sha(m)
    trace=fit(m,h,items,a.seed,a.smoke)
    m.eval();h.eval()
    verify=contract(m,items[0][:8])
    capture_held(m,a.data,a.held,a.smoke)
    test=evaluate(h,torch.load(a.held,map_location='cpu',weights_only=True))
    if a.save:
        assert not a.smoke
        torch.save(dict(format='scaled-C-literal-research-v1',width=WIDTHS[a.arm],seed=a.seed,
                        writer=m.state_dict(),decoder=h.state_dict(),steps=STEPS),a.save)
    print(json.dumps(dict(arm=a.arm,seed=a.seed,width=WIDTHS[a.arm],params=sum(p.numel() for p in m.parameters()),
        readout_params=sum(p.numel() for p in h.parameters()),fit_hash=items[-1],initial=initial,
        final=state_sha(m),trace=trace,smoke=a.smoke,contract=verify,held_rows=8 if a.smoke else TEST_N,
        results=test),allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('--held',type=Path,required=True)
    p.add_argument('--arm',choices=tuple(WIDTHS),required=True)
    p.add_argument('--seed',type=int,choices=SEEDS,required=True)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--save',type=Path)
    main(p.parse_args())
