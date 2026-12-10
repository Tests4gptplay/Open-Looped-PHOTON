"""Matched natural-text fine-tuning and sequential timing for accepted-blend."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import struct
import sys
import time

import torch
from torch.nn import functional as F

from check_recgen_commit_write import audit
from kv_multikey import SEEDS
from looped_photon_v07_char_lm import VOCAB, corpus as alice, encode, windows
from looped_photon_v08_oz_replication import oz
from looped_photon_v07_model import slots
from recgen_commit_write import CommitWriteBridge

STEPS=160
BATCH=8
PRED=8
HELD={24:64,64:128,112:64}


def load(weights,policy):
    model=CommitWriteBridge(policy=policy,**weights["config"])
    model.load_state_dict(weights["state_dict"],strict=True)
    return model


@torch.no_grad()
def evaluate(model,test):
    model.eval()
    result={}
    for p,seq in test.items():
        values=[];hits=[]
        for x in seq.split(32):
            y=x[:,p:]
            z,_=model.score(x[:,:p],y)
            vals=(z.double().logsumexp(-1)-z.double().gather(-1,y[:,:,None]).squeeze(-1))
            values.extend(vals.mean(1).tolist())
            hits.extend((z.argmax(-1)==y).sum(1).tolist())
        result[p]=dict(ce=sum(values)/len(values),accuracy=sum(hits)/(len(values)*PRED),
                       targets=len(values)*PRED,window_ce=values)
    return result


def crop_forward(model,x,p):
    with torch.no_grad():
        state=model.prefill(x[:,:p])
    logits=[]
    for tok in x[:,p:].split(1,1):
        d=model.predict(state)
        logits.append(d.logits)
        state=model.accept(state,d,tok)
    return torch.cat(logits,1)


def train(model,data,seed,steps):
    model.train()
    rng=torch.Generator().manual_seed(697019+seed)
    opt=torch.optim.AdamW(model.parameters(),lr=.0008)
    identity=sha256()
    trace=[]
    for j in range(steps):
        p=(16,32)[j%2]
        starts=torch.randint(len(data)-(p+PRED)+1,(BATCH,),generator=rng)
        identity.update(struct.pack("<"+"I"*(BATCH+1),p,*starts.tolist()))
        x=data[starts[:,None]+torch.arange(p+PRED)[None,:]]
        logits=crop_forward(model,x,p)
        target=x[:,p:]
        loss=F.cross_entropy(logits.flatten(0,1),target.flatten())
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        if (j+1)%40==0 or j+1==steps:
            point=dict(step=j+1,loss=float(loss.detach()),grad_norm=float(grad.detach()))
            trace.append(point)
            print(model.policy,seed,point,file=sys.stderr,flush=True)
    return identity.hexdigest(),trace


@torch.no_grad()
def timing(weights,x):
    p=64;y=x[:,p:]
    mm={k:load(weights,k).eval() for k in ("native","blend")}
    states={k:m.prefill(x[:,:p]) for k,m in mm.items()}
    def step(k):
        m=mm[k];s=states[k]
        for t in y.split(1,1):
            s=m.accept(s,m.predict(s),t)
        assert s.commits==states[k].commits+2 and slots(s)==slots(states[k])+2
    for k in mm:
        for _ in range(8):
            step(k)
    times={k:[] for k in mm}
    for j in range(6):
        for k in (("native","blend") if j%2==0 else ("blend","native")):
            begin=time.perf_counter()
            for _ in range(16):
                step(k)
            times[k].append((time.perf_counter()-begin)*1000/(16*PRED))
    med={k:median(v) for k,v in times.items()}
    return dict(ms_per_char=med,batches=times,relative_overhead=med["blend"]/med["native"]-1)


def main(a):
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    weights=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
    assert weights["arm"]=="B" and weights["alphabet"]==VOCAB and weights["seed"]==7407
    train_text,held=(alice if a.book=="alice" else oz)(a.text)
    test={p:encode(windows(held,4 if a.smoke else n,p+PRED,64123+p,exclude=train_text))
          for p,n in HELD.items()}
    common=dict(book=a.book,source_sha256=sha256(a.text.read_bytes()).hexdigest(),
                checkpoint_sha256=sha256(a.checkpoint.read_bytes()).hexdigest(),
                torch_version=torch.__version__)
    if a.timing:
        assert not a.smoke
        print(json.dumps(dict(**common,timing=timing(weights,test[64][:1])),indent=2))
        return
    torch.manual_seed(a.seed)
    m=load(weights,a.policy)
    f=evaluate(m,test) if a.seed==SEEDS[0] and not a.smoke else None
    steps=2 if a.smoke else STEPS
    samples,trace=train(m,encode([train_text])[0],a.seed,steps)
    stats=evaluate(m,test)
    contracts=audit(m,VOCAB)
    print(json.dumps(dict(**common,policy=a.policy,seed=a.seed,steps=steps,batch=BATCH,predicted=PRED,
                          batch_sha256=samples,trace=trace,scores=stats,frozen=f,contract=contracts),
                     indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("book",choices=("alice","oz"))
    p.add_argument("text",type=Path)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("--policy",choices=("native","blend"),default="native")
    p.add_argument("--seed",type=int,choices=SEEDS,default=SEEDS[0])
    p.add_argument("--timing",action="store_true")
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())
