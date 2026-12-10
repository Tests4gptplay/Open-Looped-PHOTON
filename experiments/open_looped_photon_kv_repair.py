"""Post-accept RecGen write and learned remote KV reader; synthetic task only."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from looped_photon_v05_recgen_cache import KV
from looped_photon_v07_char_lm import VOCAB
from looped_photon_v07_model import slots
from looped_photon_v08_boundary_bridge import BoundaryBridge


class AcceptedWrite(BoundaryBridge):
    """Record an observation only once the whole group is accepted."""
    write=False
    tail_scale=0.
    reencode=True

    def accept(self,s,d,t):
        if not self.write or s.pending.size(1)+1 != self.group:
            return super().accept(s,d,t)
        # Keep the native checks ahead of any optional re-encoding.
        if d.source is not s or t.shape != (s.pending.size(0),1) or t.dtype != torch.long:
            return super().accept(s,d,t)
        c=d
        if self.reencode:
            observed=torch.cat((s.pending,t),dim=1)
            fine=self.core.fine_encoder(self.core.chunker1(self.embed(observed)))
            c=replace(d,bottleneck=(d.bottleneck+fine)*.5)
        out=super().accept(s,c,t)
        if self.tail_scale:
            # Same dtype, dimensions and slot count; preserve existing K and all
            # older V. Reserve a strong, content-derived residual in the tail
            # coordinates of the *new* V only (no task IDs supplied).
            oldv=out.kv.v[:,:,-1,:]
            emb=self.embed(t)[:,0]
            feature=F.normalize(emb,dim=-1)*(emb.size(-1)**.5)*self.tail_scale
            feature=F.pad(feature,(oldv.size(1)*oldv.size(2)-emb.size(-1),0))
            value=(oldv+feature.reshape_as(oldv)).unsqueeze(2)
            out=replace(out,kv=KV(out.kv.k,torch.cat((out.kv.v[:,:,:-1,:],value),dim=2)))
        return replace(out,fine=d.bottleneck[:,-1:]) if self.reencode else out


class Reader(nn.Module):
    def __init__(self,dk,dh,vocab):
        super().__init__()
        self.query=nn.Sequential(nn.LayerNorm(dh),nn.Linear(dh,24))
        self.key=nn.Sequential(nn.LayerNorm(2*dk),nn.Linear(2*dk,48),nn.GELU(),nn.Linear(48,24))
        self.value=nn.Sequential(nn.LayerNorm(2*dk),nn.Linear(2*dk,48),nn.GELU(),nn.Linear(48,32))
        self.out=nn.Sequential(nn.Linear(dh+32,48),nn.GELU(),nn.Linear(48,vocab))

    def forward(self,h,k,base):
        scores=(self.key(k)*self.query(h)[:,None,:]).sum(-1)/(24**.5)
        read=(scores.softmax(-1).unsqueeze(-1)*self.value(k)).sum(1)
        return base+self.out(torch.cat((h,read),-1))


def pair_flip(x):
    return x.roll(x.size(0)//2,0)


def cache_features(state):
    return torch.cat([t.transpose(1,2).flatten(2) for t in (state.kv.k,state.kv.v)],-1)


def example(n,lag,seed,decoy=False,symbols="az"):
    g=torch.Generator().manual_seed(seed)
    allowed=torch.tensor([VOCAB.index(c) for c in "bcdfghijklmnpqrstuvw" if c not in symbols])
    # Random early position. The first two groups always prefill shared filler.
    nslots=lag+6
    r=allowed[torch.randint(len(allowed),(n,nslots*4),generator=g)]
    pos=torch.randint(2,5,(n,),generator=g)*4
    i=torch.arange(n)
    # One address marker; a matched main experiment has one labelled record.
    r[i,pos]=VOCAB.index(":")
    r[:,-1]=VOCAB.index("?")
    x=r.repeat(2,1)
    pos=pos.repeat(2)
    ids=torch.tensor([VOCAB.index(c) for c in symbols])
    y=ids.repeat_interleave(n)
    x[torch.arange(2*n),pos+3]=y
    if decoy:
        q=torch.where(pos==8,12,8)
        x[torch.arange(2*n),q]=VOCAB.index(";")
        x[torch.arange(2*n),q+3]=pair_flip(y)
    assert torch.equal(x[:,-4:],pair_flip(x[:,-4:]))
    assert (x!=pair_flip(x)).sum(-1).eq(2 if decoy else 1).all()
    return x,y,pos//4


@torch.no_grad()
def capture(m,data,want_states=False,neutralize=True):
    x,y,idx=data
    parts=[]
    for rows in torch.arange(x.size(0)).split(128):
        z=x[rows]
        s=m.prefill(z[:,:8])
        for j in range(8,z.size(1)):
            d=m.predict(s)
            old=s
            s=m.accept(s,d,z[:,j:j+1])
            if j%4!=3:
                assert s.kv is old.kv
            else:
                assert slots(s)==slots(old)+1 and s.commits==old.commits+1
                assert torch.equal(s.kv.k[:,:,:-1],old.kv.k)
                assert torch.equal(s.kv.v[:,:,:-1],old.kv.v)
        parts.append(s)
    st=replace(parts[0],
        kv=KV(torch.cat([s.kv.k for s in parts]),torch.cat([s.kv.v for s in parts])),
        top=torch.cat([s.top for s in parts]),fine=torch.cat([s.fine for s in parts]),
        previous=torch.cat([s.previous for s in parts]),pending=torch.cat([s.pending for s in parts]))
    assert torch.equal(st.previous,pair_flip(st.previous))
    if neutralize:
        st=replace(st,fine=(st.fine+pair_flip(st.fine))/2)
    d=m.predict(st)
    f=(d.token_hidden[:,0],cache_features(st),d.logits[:,0],y,idx)
    if want_states:
        return f,st
    return f


def src_delta(f):
    _,k,_,_,idx=f
    r=k[torch.arange(len(k)),idx]
    return float((r-pair_flip(r)).abs().max())


def training(reader,train,seed,steps):
    opt=torch.optim.AdamW(reader.parameters(),lr=.0025)
    g=torch.Generator().manual_seed(seed+131)
    for t in range(steps):
        h,k,b,y,_=train[t%len(train)]
        ix=torch.randint(len(y),(64,),generator=g)
        out=reader(h[ix],k[ix],b[ix])
        loss=F.cross_entropy(out,y[ix])
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


def stat(logits,y,ids):
    a=logits.argmax(-1)
    v=logits[:,ids].argmax(-1)
    b=torch.tensor(ids)[v]
    lim=y.size(0)//2
    hit=a==y
    return dict(accuracy=float(hit.float().mean()),binary_accuracy=float((b==y).float().mean()),
                paired=float((hit[:lim]&hit[lim:]).float().mean()),ce=float(F.cross_entropy(logits,y)))


@torch.no_grad()
def measure(m,reader,test,state,ids):
    h,k,b,y,idx=test
    a=reader(h,k,b)
    # Swap only K/V and actually rerun the model, retaining other recipient state.
    other=replace(state,kv=KV(pair_flip(state.kv.k),pair_flip(state.kv.v)))
    d=m.predict(other)
    donor=reader(d.token_hidden[:,0],cache_features(other),d.logits[:,0])
    assert torch.allclose(donor,pair_flip(a),atol=5e-5,rtol=0)
    # Remove differential remote information, including base effects on h.
    blank=replace(state,kv=None,top=m.core.start_coarse.expand_as(state.top))
    dm=m.predict(blank)
    null_out=reader(dm.token_hidden[:,0],torch.zeros_like(k),dm.logits[:,0])
    assert torch.equal(null_out,pair_flip(null_out))
    # Swap just the slot of the addressed record. Do not tell reader its index.
    row=torch.arange(k.size(0))
    ko,vo=state.kv.k.clone(),state.kv.v.clone()
    ko[row,:,idx,:]=pair_flip(ko)[row,:,idx,:]
    vo[row,:,idx,:]=pair_flip(vo)[row,:,idx,:]
    single=replace(state,kv=KV(ko,vo))
    ds=m.predict(single)
    slot_out=reader(ds.token_hidden[:,0],cache_features(single),ds.logits[:,0])
    return dict(full=stat(a,y,ids),swapped=stat(donor,pair_flip(y),ids),
                source_slot_swap=stat(slot_out,pair_flip(y),ids),no_kv=stat(null_out,y,ids),
                untrained_base=stat(b,y,ids),source_slot_max_delta=src_delta(test))


@torch.no_grad()
def real_free_contract(m,reader,states,data):
    # Actual stream, independent source prompt. Generate the first answer
    # without exposing its label, then accept the generated token exactly once.
    x,y,_=data
    x=x[:4]
    s=m.prefill(x[:,:8])
    for j in range(8,x.size(1)):
        s=m.accept(s,m.predict(s),x[:,j:j+1])
    d=m.predict(s)
    pred=reader(d.token_hidden[:,0],cache_features(s),d.logits[:,0]).argmax(-1,keepdim=True)
    out=m.accept(s,d,pred)
    assert out.kv is s.kv
    assert torch.equal(out.pending,pred)
    return [VOCAB[i] for i in pred.flatten().tolist()]


def main(a):
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    ck=torch.load(a.weights,weights_only=True,map_location="cpu")
    m=AcceptedWrite(**ck["config"]).eval().requires_grad_(False)
    m.load_state_dict(ck["state_dict"],strict=True)
    assert ck["alphabet"]==VOCAB and m.group==4
    ids=[VOCAB.index(c) for c in "az"]
    metrics=[]
    for write in ((True,) if a.direct_value else (False,True)):
        m.write=write
        m.tail_scale=2. if a.direct_value else 0.
        tr=[capture(m,example(256,l,1277+l)) for l in (1,4)]
        tests=[]
        for label,l,decoy in (("lag1",1,False),("lag4",4,False),("lag16",16,False),
                              ("lag32",32,False),("decoy",4,True)):
            data=example(128,l,9700+l+int(decoy)*100,decoy)
            f,s=capture(m,data,True)
            if not decoy:
                assert (src_delta(f)>0)==write
            tests.append((label,f,s,data))
        for seed in a.seeds:
            torch.manual_seed(seed)
            rd=Reader(m.core.d2,m.core.d0,len(VOCAB)).eval()
            training(rd,tr,seed,a.steps)
            results={label:measure(m,rd,f,s,ids) for label,f,s,_ in tests}
            if a.save and seed==a.seeds[0]:
                fn=Path(str(a.save)+("-observed.pt" if write else "-native.pt"))
                torch.save(dict(reader=rd.state_dict(),write=write,tail_scale=m.tail_scale,seed=seed,config=ck["config"],
                                base_sha256=hashlib.sha256(a.weights.read_bytes()).hexdigest()),fn)
                d=torch.load(fn,weights_only=True,map_location="cpu")
                restored=Reader(m.core.d2,m.core.d0,len(VOCAB)).eval()
                restored.load_state_dict(d["reader"],strict=True)
                assert measure(m,restored,tests[0][1],tests[0][2],ids)==results["lag1"]
            else:
                fn=None
            metrics.append(dict(write="accepted" if write else "native",seed=seed,metrics=results,
              actual_free=real_free_contract(m,rd,tests[0][2],tests[0][3]),
              reader_params=sum(p.numel() for p in rd.parameters()),
              reader_sha256=hashlib.sha256(fn.read_bytes()).hexdigest() if fn else None))
            print(write,seed,[(k,round(v["full"]["accuracy"],3)) for k,v in results.items()],flush=True,file=__import__("sys").stderr)
    print(json.dumps(dict(steps=a.steps,direct_value=a.direct_value,base_sha256=hashlib.sha256(a.weights.read_bytes()).hexdigest(),
                          torch_version=torch.__version__,runs=metrics),indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("weights",type=Path)
    p.add_argument("--steps",type=int,default=400)
    p.add_argument("--seeds",type=int,nargs="+",default=[9011,9021,9031])
    p.add_argument("--save",type=Path)
    p.add_argument("--direct-value",action="store_true")
    main(p.parse_args())
