"""Width-only v0.8-B control: matched real character data and native stream."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

from kv_native_stream_readout import StreamingReadout, VOCAB, alice, oz, encode, windows
from kv_natural_oracle import examples
from looped_photon_hierarchy_chain_v04 import LoopedPhotonHierarchyPrototype
from looped_photon_v08_boundary_bridge import BoundaryBridge
from looped_photon_v07_char_lm import eval_model


class Wide(StreamingReadout):
    """The upstream constructor fixes widths; mirror the small init except dimensions."""
    def __init__(self,width):
        nn.Module.__init__(self)
        self.core=LoopedPhotonHierarchyPrototype(d0=12*width,d1=16*width,d2=16*width,vocab=len(VOCAB))
        self.embed=nn.Embedding(len(VOCAB),self.core.d0)
        self.depth,self.rho=2,.5
        self.group=self.core.chunk1*self.core.chunk2
        self.reader=None
        self.mode="native"


@torch.no_grad()
def language(m,rows):
    out={}
    m.eval()
    for width in (40,256):
        stats=[]
        for start in range(0,len(rows),32):
            sub=rows[start:start+32]
            x=encode([r[1][-width:] for r in sub])
            y=encode([r[2][:1] for r in sub]).squeeze(1)
            s=m.prefill(x);d=m.predict(s)
            assert s.commits==width//4
            z=d.logits[:,0]
            for r,n,h in zip(sub,F.cross_entropy(z,y,reduction="none").tolist(),(z.argmax(1)==y).tolist(),strict=True):
                stats.append({"id":r[0],"nll":n,"correct":h})
        out[width]=dict(count=len(stats),nll=sum(r["nll"] for r in stats)/len(stats),
                        acc=sum(r["correct"] for r in stats)/len(stats),items=stats)
    return out


def main(a):
    assert a.seed in (7407,7417,7433)
    torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    tr,ah=alice(a.alice);oztrain,oh=oz(a.oz)
    assert not a.width==0
    n=16 if a.smoke else 256
    context,new=13,8
    sets={"alice":encode(windows(ah,n,context+new,276531,exclude=tr)),
          "oz":encode(windows(oh,n,context+new,276531,exclude=tr))}
    train=encode([tr])[0]
    rows=examples(a.lambada)
    assert not any(x+w in tr for _,x,w,*_ in rows)
    if a.smoke: rows=rows[:8]
    torch.manual_seed(a.seed)
    m=Wide(a.width)
    if a.width==1:
        torch.manual_seed(a.seed); ref=BoundaryBridge(vocab=len(VOCAB))
        assert set(ref.state_dict())==set(m.state_dict())
        assert all(torch.equal(p,m.state_dict()[k]) for k,p in ref.state_dict().items())
    initial={k:eval_model(m,t,context) for k,t in sets.items()}
    opt=torch.optim.AdamW(m.parameters(),lr=.0025)
    g=torch.Generator().manual_seed(59031)
    batch=hashlib.sha256(); traintrace=[]
    steps=2 if a.smoke else 240
    for i in range(steps):
        m.train()
        ix=torch.randint(len(train)-context-new+1,(12,),generator=g)
        seq=train[ix[:,None]+torch.arange(context+new)[None,:]]
        batch.update(bytes(seq.flatten().tolist()))
        y=seq[:,context:]
        z,_=m.score(seq[:,:context],y)
        loss=F.cross_entropy(z.flatten(0,1),y.flatten())
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True);loss.backward()
        gn=torch.nn.utils.clip_grad_norm_(m.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        if (i+1)%40==0 or i+1==steps:
            traintrace.append([i+1,float(loss.detach()),float(gn)])
            print(a.seed,a.width,traintrace[-1],file=sys.stderr,flush=True)
    final={k:eval_model(m,t,context) for k,t in sets.items()}
    m.eval()
    t=sets["alice"][:4]
    with torch.no_grad():
        y,z,s,_=m.generate(t[:,:context],8)
        replay,ss=m.score(t[:,:context],y)
        assert torch.equal(z,replay) and torch.equal(s.kv.k,ss.kv.k) and torch.equal(s.kv.v,ss.kv.v)
        p=t[:,:context];r=t[:,context:]
        logits,_=m.score(p,r)
        r=r.clone();r[:,1:]=(r[:,1:]+1)%len(VOCAB)
        alt,_=m.score(p,r)
        assert torch.equal(logits[:,:2],alt[:,:2])
    print(json.dumps(dict(seed=a.seed,width=a.width,params=sum(p.numel() for p in m.parameters()),
        batch_sha256=batch.hexdigest(),torch_version=torch.__version__,alice_sha=hashlib.sha256(a.alice.read_bytes()).hexdigest(),
        oz_sha=hashlib.sha256(a.oz.read_bytes()).hexdigest(),steps=steps,target_tokens=steps*12*8,
        final=final,initial=initial,trace=traintrace,lexical=language(m,rows),replay_exact=True,future_causal=True,
        smoke=a.smoke),indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("alice","oz","lambada"): p.add_argument(k,type=Path)
    p.add_argument("width",type=int,choices=(1,2))
    p.add_argument("seed",type=int)
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())
