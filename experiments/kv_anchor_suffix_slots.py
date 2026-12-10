"""Decode absolute within-slot characters, then use them as suffix evidence."""
import argparse, copy, hashlib, json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from kv_anchor_suffix_tune import FORMS, SEEDS, qualify, novel, evaluate
from kv_anchor_suffix_autoregressive import PINS
from kv_natural_prefix_address import model, LET
from kv_natural_prefix_optin import open_read
from kv_native_stream_readout import VOCAB, encode, windows
from kv_prefix_anchor_counterfactual import mine

LET_IDX=torch.tensor([VOCAB.index(c) for c in LET])
STOP_IDX=torch.tensor([i for i,c in enumerate(VOCAB) if c not in LET])

def data(a):
    jt=novel(a.jane,PINS["jane"]);mt=novel(a.moby,PINS["moby"])
    tr=[]
    for i,t in enumerate((jt,mt)):
        tr+=windows(t,24 if a.smoke else 448,128,564093+17*i)
    held={}
    for j,(k,t) in enumerate((("dracula",novel(a.dracula,a.dracula_sha)),
                              ("time_machine",novel(a.time,a.time_sha)))):
        for i,fmt in enumerate(FORMS):
            rs=qualify(mine(t,fmt,8 if a.smoke else 64,564119+j*103+i*17,2 if i!=1 else 3,
                              history_exclude=jt+" "+mt))
            assert len(rs)>=(4 if a.smoke else 24),(k,i,len(rs))
            held[f"{k}/{i}"]=rs
    return tr,held

@torch.no_grad()
def capture(m,rows):
    result=[]
    for i in range(0,len(rows),48):
        x=encode(rows[i:i+48]);s=m.prefill(x);assert s.commits==32
        z=torch.cat((s.kv.k.transpose(1,2).flatten(2),s.kv.v.transpose(1,2).flatten(2)),2)
        groups=z.unfold(1,2,1).transpose(2,3).flatten(2)[:,2:]
        text=x.reshape(len(x),32,4).unfold(1,2,1).transpose(2,3).flatten(2)[:,2:]
        assert text.size(2)==8 and groups.size(1)==text.size(1)
        result.append((groups.flatten(0,1),text.flatten(0,1)))
    return tuple(torch.cat(v) for v in zip(*result))

class Tokens(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.net=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,192),nn.GELU(),
                   nn.Linear(192,192),nn.GELU(),nn.Linear(192,8*len(VOCAB)))
    def forward(self,x):
        return self.net(x).reshape(len(x),8,len(VOCAB))

class Read(nn.Module):
    def __init__(self,initial,slots):
        super().__init__()
        self.prior=copy.deepcopy(initial).eval().requires_grad_(False)
        self.slots=slots

    def forward(self,q,kv):
        prior=self.prior(q,kv)
        positions=q[:,-4:].argmax(1)
        cue=3-(q[:,54:81].argmax(1)==26).long()
        offsets=positions[:,None]+cue[:,None]+torch.arange(7)
        known=self.slots(kv).log_softmax(2)
        val=known.gather(1,offsets.clamp_max(7)[:,:,None].expand(-1,-1,known.size(2)))
        letters=val[:,:,LET_IDX]
        stop=val[:,:,STOP_IDX].logsumexp(2,keepdim=True)
        span=torch.cat((letters,stop),2)
        beyond=offsets>=8
        # The explicit route established this word fits entirely before or at the
        # end of these two slots. No target length or downstream token is passed.
        if beyond.any():
            boundary=span.new_full((27,),-16.)
            boundary[-1]=0.
            span=torch.where(beyond[:,:,None],boundary,span)
        return prior+.85*span

def fit(net,d,seed,steps):
    g=torch.Generator().manual_seed(seed+650701)
    x,y=d
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    trace=[]
    for j in range(steps):
        i=torch.randint(len(x),(160,),generator=g)
        z=net(x[i])
        loss=F.cross_entropy(z.flatten(0,1),y[i].flatten())
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True);opt.step()
        if (j+1)%100==0 or j+1==steps:
            trace.append([j+1,float(loss.detach()),float((z.argmax(2)==y[i]).float().mean())])
    return trace

def main(a):
    torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    tr,held=data(a)
    if a.counts:
        print(json.dumps(dict(carriers=len(tr),held={k:len(v) for k,v in held.items()})));return
    assert hashlib.sha256(a.head.read_bytes()).hexdigest()=="f42e68e13dae788973a7945669e3e02517c03eb4ef23f5650433b85d9e867f79"
    m=model(a); prior,info=open_read(a.head)
    a.out.mkdir(parents=True,exist_ok=True)
    if a.capture:
        ft=capture(m,tr)
        torch.save(dict(features=ft,fit_hash=hashlib.sha256(repr(tr).encode()).hexdigest()),a.out/"slot-train.pt")
        return
    if a.baseline:
        res=evaluate(m,prior,held)
        print(json.dumps(dict(panels=res),separators=(",",":")));return
    d=torch.load(a.out/"slot-train.pt",map_location="cpu",weights_only=True)
    assert d["fit_hash"]==hashlib.sha256(repr(tr).encode()).hexdigest()
    f=d["features"]
    torch.manual_seed(a.seed)
    token=Tokens(f[0].size(1)).eval()
    trace=fit(token,f,a.seed,2 if a.smoke else 800)
    r=Read(prior,token).eval()
    ev=evaluate(m,r,held)
    if not a.smoke:
        torch.save(dict(format="anchor-absolute-slot-v1",state_dict=r.state_dict(),slot_dim=f[0].size(1),
              prior_dim=info["dim"],seed=a.seed,alpha=.009),a.out/f"positions-{a.seed}.pt")
    print(json.dumps(dict(seed=a.seed,trainable=sum(p.numel() for p in token.parameters()),trace=trace,
          fit_windows=len(f[0]),fit_hash=d["fit_hash"],panels=ev,torch=torch.__version__),separators=(",",":")))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("jane","moby","dracula","time","base","head","out"):p.add_argument(k,type=Path)
    for k in ("dracula","time"):p.add_argument("--"+k+"-sha",required=True)
    for k in ("counts","capture","baseline","smoke"):p.add_argument("--"+k,action="store_true")
    p.add_argument("--seed",type=int,choices=SEEDS,default=1501)
    main(p.parse_args())
