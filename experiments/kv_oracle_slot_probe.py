"""Separate writing, slot selection and readout on prose-carried causal pairs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

import kv_native_stream_readout as e
import kv_remote_mention as natural
from open_looped_photon_kv_repair import AcceptedWrite

KEYS=torch.tensor([e.VOCAB.index(c) for c in "2468"])
VAL=torch.tensor([e.VOCAB.index(c) for c in "az"])
PHASES={"first":0,"last":3}


class Observed(e.StreamingReadout,AcceptedWrite):
    write=True
    tail_scale=2.


def examples(rows,phase,seed,with_irrelevant):
    rand=torch.Generator().manual_seed(seed)
    x=e.encode(rows)
    n=len(x)
    row=torch.arange(n)
    target=6+torch.randint(15,(n,),generator=rand)
    decoy=6+(target-6+torch.randint(1,15,(n,),generator=rand))%15
    ii=torch.rand(n,4,generator=rand).argsort(1)[:,:2]
    q,other=KEYS[ii].T
    y=torch.randint(2,(n,),generator=rand)
    off=torch.randint(2,(n,),generator=rand)
    pos=4*target[:,None]+torch.arange(4)
    neg=4*decoy[:,None]+torch.arange(4)
    c=e.VOCAB.index(":");s=e.VOCAB.index(";");p=e.VOCAB.index("?")
    def record(key,val):
        sep=torch.full_like(key,c);end=torch.full_like(key,s)
        return torch.stack((val,sep,key,end) if phase==0 else (sep,key,end,val),dim=1)
    x[row[:,None],pos]=record(q,VAL[y])
    x[row[:,None],neg]=record(other,VAL[off])
    x[:,-4:]=torch.stack((torch.full_like(q,e.VOCAB.index(" ")),torch.full_like(q,p),q,torch.full_like(q,p)),1)
    alt=x.clone();alt[row,pos[:,phase]]=VAL[1-y]
    more=[x,alt]
    if with_irrelevant:
        unc=x.clone();unc[row,neg[:,phase]]=VAL[1-off]
        more.append(unc)
    assert torch.equal(x[:,-44:],alt[:,-44:])
    assert torch.all((x!=alt).sum(-1)==1)
    if with_irrelevant:
        assert torch.equal(x[:,-44:],unc[:,-44:]) and torch.all((x!=unc).sum(-1)==1)
    return torch.cat(more),q.repeat(len(more)),target.repeat(len(more)),torch.cat([y,1-y]+([y] if with_irrelevant else []))


@torch.no_grad()
def capture(m,data):
    x,q,target,y=data
    xs=[]
    for z in x.split(64):
        s=m.prefill(z)
        assert s.commits==32 and e.slots(s)==32 and s.pending.size(1)==0
        d=m.predict(s)
        h,k,v,b=m.features(s,d)
        xs.append((k,v,b[:,VAL]))
    k,v,b=(torch.cat(r) for r in zip(*xs))
    q=m.embed(q)
    return q,k,v,b,target,y


def train(tr,seed):
    q,k,v,b,t,y=tr
    row=torch.arange(len(y))
    kv=torch.cat((k,v),-1)
    torch.manual_seed(seed)
    reader=nn.Sequential(nn.Linear(kv.size(-1),48),nn.GELU(),nn.Linear(48,2))
    route_q=nn.Linear(q.size(-1),24)
    route_k=nn.Sequential(nn.LayerNorm(kv.size(-1)),nn.Linear(kv.size(-1),40),nn.GELU(),nn.Linear(40,24))
    rng=torch.Generator().manual_seed(seed+13211)
    opt=torch.optim.AdamW(reader.parameters(),lr=.003)
    oracle=kv[row,t]
    for _ in range(200):
        i=torch.randint(len(y),(64,),generator=rng)
        l=F.cross_entropy(reader(oracle[i]),y[i]);assert torch.isfinite(l)
        opt.zero_grad(set_to_none=True);l.backward();opt.step()
    reader.requires_grad_(False)
    opt=torch.optim.AdamW(list(route_q.parameters())+list(route_k.parameters()),lr=.003)
    rng=torch.Generator().manual_seed(seed+13991)
    for _ in range(250):
        i=torch.randint(len(y),(64,),generator=rng)
        score=(route_q(q[i])[:,None]*route_k(kv[i])).sum(-1)/(24**.5)
        l=F.cross_entropy(score,t[i]);assert torch.isfinite(l)
        opt.zero_grad(set_to_none=True);l.backward();opt.step()
    return reader.eval(),route_q.eval(),route_k.eval()


@torch.no_grad()
def evaluate(head,f):
    reader,uq,uk=head
    q,k,v,b,t,y=f
    kv=torch.cat((k,v),-1)
    row=torch.arange(len(y));n=len(y)//3
    score=(uq(q)[:,None]*uk(kv)).sum(-1)/(24**.5)
    mx,idx=score.topk(2,1)
    gathered=kv.gather(1,idx[:,:,None].expand(-1,-1,kv.size(-1)))
    variants=dict(native=b,oracle=reader(kv[row,t]),top1=reader(gathered[:,0]),
                  top2=reader((mx.softmax(1)[:,:,None]*gathered).sum(1)),
                  following=reader(kv[row,t+1]),early=reader(kv[:,2]),no_kv=reader(torch.zeros_like(kv[:,2])))
    def metrics(l):
        a=l.argmax(-1)
        hit=a==y
        return dict(acc=float(hit[:2*n].float().mean()),both=float((hit[:n]&hit[n:2*n]).float().mean()),
                    irrelevant_stable=float((a[:n]==a[2*n:]).float().mean()),
                    irrelevant_stable_and_correct=float(((a[:n]==a[2*n:])&hit[:n]).float().mean()))
    dlt=(kv[row,t][:n]-kv[row,t][n:2*n]).abs().amax(-1)
    note=dict(oracle_exact_equal_pairs=int((dlt==0).sum()),oracle_max_kv_delta=float(dlt.max()),
              top1_hit=float((idx[:2*n,0]==t[:2*n]).float().mean()),
              top2_hit=float((idx[:2*n]==t[:2*n,None]).any(1).float().mean()))
    return dict(metrics={key:metrics(z) for key,z in variants.items()},route=note)


@torch.no_grad()
def prose(m,head,a,train_text,held_text):
    result={}
    for study in ("names","lexical"):
        cases=natural.choose(a.book,train_text,held_text,study)
        if not cases:
            result[study]=dict(n=0);continue
        n=len(cases)
        f1=natural.prefix_states(m,[x["original"] for x in cases])
        f2=natural.prefix_states(m,[x["edited"] for x in cases])
        feat=tuple(torch.cat((p,q)) for p,q in zip(f1,f2))
        h,k,v,b=feat
        score=(head.k(k)*head.q(h)[:,None]).sum(-1)*.25
        def read(mask):
            pooled=(score.masked_fill(~mask,-torch.inf).softmax(1)[:,:,None]*head.v(v)).sum(1)
            return b+head.out(torch.cat((h,pooled),1))
        exact=torch.zeros_like(score,dtype=torch.bool)
        wrong=exact.clone()
        for i,row in enumerate(cases):
            start=row["mention_offset"]-(row["offset"]-natural.PREFIX)
            idx=list(range(start//4,(start+len(row["target"])-1)//4+1))
            other=[(j+k.size(1)//3)%k.size(1) for j in idx]
            assert not (set(idx)&set(other))
            exact[[i,i+n],torch.tensor(idx)[:,None]]=True
            wrong[[i,i+n],torch.tensor(other)[:,None]]=True
        z=dict(top2=head(*feat,"top2"),forced_source=read(exact),forced_other=read(wrong))
        result[study]={k:natural.measure(p,cases)["result"]["all"] for k,p in z.items()}
    return result


def main(a):
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    ck=torch.load(a.base,weights_only=True,map_location="cpu")
    cls=Observed if a.writer=="accepted" else e.StreamingReadout
    net=cls(**ck["config"]).eval()
    net.load_state_dict(ck["state_dict"],strict=True)
    net.requires_grad_(False)
    assert ck["alphabet"]==e.VOCAB
    tr,te=(e.alice if a.book=="alice" else e.oz)(a.text)
    train_rows=e.windows(tr,256,128,71318)
    test_rows=e.windows(te,128,128,71461,exclude=tr)
    outcomes=[]
    for phase,idx in PHASES.items():
        print(a.book,a.writer,phase,"capture",file=sys.stderr,flush=True)
        f=capture(net,examples(train_rows,idx,150781,False))
        g=capture(net,examples(test_rows,idx,160147,True))
        runs=[]
        for seed in e.SEEDS:
            result=evaluate(train(f,seed),g)
            runs.append(dict(seed=seed,**result))
            print(a.book,a.writer,phase,seed,result["metrics"]["oracle"]["both"],
                  result["metrics"]["top1"]["both"],result["route"],file=sys.stderr,flush=True)
        outcomes.append(dict(phase=phase,runs=runs))
    digest=hashlib.sha256(a.base.read_bytes()).hexdigest()
    out=dict(book=a.book,writer=a.writer,base_sha256=digest,
             corpus_sha256=hashlib.sha256(a.text.read_bytes()).hexdigest(),torch_version=torch.__version__,
             train_pairs_per_phase=len(train_rows),test_pairs_per_phase=len(test_rows),outcomes=outcomes)
    if a.prior:
        assert a.writer=="native"
        old=torch.load(a.prior,weights_only=True)
        assert old["base_sha256"]==digest
        h,z,_,_,_,_=g
        head=e.Readout(net.core.d0,z.size(-1)).eval(); head.load_state_dict(old["reader"],strict=True)
        out["natural"]=prose(net,head,a,tr,te)
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("book",choices=("alice","oz"))
    p.add_argument("text",type=Path)
    p.add_argument("base",type=Path)
    p.add_argument("--writer",choices=("native","accepted"),required=True)
    p.add_argument("--prior",type=Path)
    main(p.parse_args())
