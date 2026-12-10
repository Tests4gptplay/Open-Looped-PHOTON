"""Original binding baselines and matched streaming-stress variants."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

import looped_photon_v07_context_task as double
import looped_photon_v07_single_lookup as single
from looped_photon_v05_recgen_cache import KV
from looped_photon_v07_model import LoopedPhotonLM, slots
from open_looped_photon_kv_repair import AcceptedWrite, Reader, cache_features


class StreamingBinding(AcceptedWrite):
    def __init__(self,mode):
        super().__init__(vocab=11)
        self.write=mode!="native"
        self.tail_scale=2. if self.write else 0.
        self.reader=Reader(self.core.d2,self.core.d0,11) if mode=="reader" else None

    def prefill(self,p):
        # Replaying from empty lets the old records pass through RecGen.
        s=LoopedPhotonLM.prefill(self,p[:,:0])
        for i in range(p.size(1)):
            s=self.accept(s,self.predict(s),p[:,i:i+1])
        return s

    def predict(self,s,depth=None):
        # Use original v0.7 decoder (not v0.8's local boundary bridge).
        d=LoopedPhotonLM.predict(self,s,depth)
        if self.reader is None or s.kv is None:
            return d
        l=self.reader(d.token_hidden[:,0],cache_features(s),d.logits[:,0])
        return replace(d,logits=l[:,None,:])


def setup(task):
    if task=="single":
        train,v=double.dataset(320,5948)
        test,tv=double.dataset(96,6719)
        pair=lambda x,y:single.prompt_and_target(x,y,0)
        settings=(3701,172,24,300)
    else:
        train,v=double.dataset(256,970)
        test,tv=double.dataset(48,1177)
        pair=double.paired
        settings=(7307,702,16,200)
    key=[2,3,6,7,8,9,10,11]
    seen={tuple(row[key].tolist()) for row in train}
    use=[tuple(row[key].tolist()) not in seen for row in test]
    return train,v,test[use],tv[use],pair,settings


def same_key_base(p,query,b):
    v=p[torch.arange(len(p)),query*4]
    other=p[torch.arange(len(p)),(1-query)*4]
    alt=2+(v-2+1)%4
    alt=torch.where(alt==other,2+(alt-2+1)%4,alt)
    p2=p.clone()
    if b:
        ix=(1-query)*4
        fallback=2+(other-2+1)%4
        fallback=torch.where(fallback==v,2+(fallback-2+1)%4,fallback)
        p2[torch.arange(len(p)),ix]=fallback
    else:
        p2[torch.arange(len(p)),query*4]=alt
    return p2,alt


@torch.no_grad()
def rollout(model,s,n=3):
    tokens=[]
    for _ in range(n):
        d=model.predict(s)
        chosen=d.logits.argmax(-1)
        old=s
        s=model.accept(s,d,chosen)
        if old.pending.size(1)==3:
            assert slots(s)==slots(old)+1
            assert torch.equal(s.kv.k[:,:,:-1],old.kv.k)
            assert torch.equal(s.kv.v[:,:,:-1],old.kv.v)
        else:
            assert s.kv is old.kv
        tokens.append(chosen)
    return torch.cat(tokens,1)


@torch.no_grad()
def intervention(model,p,t):
    q=p[:,-1]
    s=model.prefill(p)
    orig=rollout(model,s)
    assert torch.equal(orig,model.generate(p,3)[0])
    total=len(q)
    outcomes={}
    for label,control in (("target",False),("non_target",True)):
        alt,changed=same_key_base(p,q,control)
        s2=model.prefill(alt)
        assert torch.equal(s2.previous,s.previous) and torch.equal(s2.pending,s.pending)
        k,v=s.kv.k.clone(),s.kv.v.clone()
        col=(1-q) if control else q
        row=torch.arange(total)
        k[row,:,col,:]=s2.kv.k[row,:,col,:]
        v[row,:,col,:]=s2.kv.v[row,:,col,:]
        updated=rollout(model,replace(s,kv=KV(k,v)))
        expected=t[:,1] if control else changed
        ok=(orig==t).all(1)
        now=(updated[:,1]==expected)
        outcomes[label]=dict(total=total,value_correct=int(now.sum()),
          orig_exact_and_intervention_correct=int((ok&now).sum()),
          unchanged_output_value=int((orig[:,1]==updated[:,1]).sum()))
    return outcomes


@torch.no_grad()
def evaluate(m,task,test,v,pair):
    original=single.evaluate(m,test,v,0) if task=="single" else double.evaluate(m,test,v)
    p,t=pair(test,v)
    newp=torch.cat((p[:,:-1],torch.randint(6,9,(len(p),16),generator=torch.Generator().manual_seed(751)),p[:,-1:]),1)
    g=m.generate(newp,3)[0]
    original["longer_16_exact"]=int((g==t).all(1).sum())
    original["longer_total"]=len(p)
    original["cache_interventions"]=intervention(m,p,t)
    return original


def main(a):
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    x,v,xt,vt,pair,(seed,bseed,batch,steps)=setup(a.task)
    if a.mode=="legacy":
        if a.task=="single":
            return single.main(0,steps,a.checkpoint)
        return double.run(steps,a.checkpoint)
    torch.manual_seed(seed)
    m=StreamingBinding(a.mode)
    opt=torch.optim.AdamW(m.parameters(),lr=.003)
    g=torch.Generator().manual_seed(bseed)
    train=[]
    for i in range(steps):
        idx=torch.randint(len(x),(batch,),generator=g)
        p,t=pair(x[idx],v[idx])
        logits,_=m.score(p,t)
        loss=F.cross_entropy(logits.flatten(0,1),t.flatten())
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (i+1)%50==0:
            train.append(float(loss.detach()))
            print(i+1,train[-1],file=sys.stderr,flush=True)
    after=evaluate(m,a.task,xt,vt,pair)
    if a.checkpoint:
        torch.save(dict(mode=a.mode,seed=seed,state_dict=m.state_dict()),a.checkpoint)
        data=torch.load(a.checkpoint,weights_only=True,map_location="cpu")
        r=StreamingBinding(data["mode"])
        r.load_state_dict(data["state_dict"],strict=True)
        assert evaluate(r,a.task,xt,vt,pair)==after
    print(json.dumps(dict(task=a.task,mode=a.mode,seed=seed,steps=steps,
                          params=sum(p.numel() for p in m.parameters()),after=after,losses=train),
                     indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=("single","double"))
    p.add_argument("mode",choices=("legacy","native","write","reader"))
    p.add_argument("--checkpoint",type=Path)
    main(p.parse_args())
