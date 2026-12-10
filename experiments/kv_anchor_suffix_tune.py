"""Fine-tune the checked large suffix head on correctly addressed, confusable KV pairs."""
import argparse, copy, hashlib, json, re, sys
from pathlib import Path
import torch
from torch.nn import functional as F
from generate import normal
from kv_native_stream_readout import VOCAB, alice, encode
from kv_natural_prefix_address import CTX, LET, ids, model
from kv_natural_prefix_optin import open_read
from kv_prefix_anchor_counterfactual import mine, run

SEEDS=(1501,1517,1531)
FORMS=(" after {} spell: {}", " following {} complete: {}", " look after {}: {}")
MARK=re.compile(r"(?im)^\*\*\*[ \t]*(START|END) OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\*\*\*[ \t]*\r?$")

def novel(path,expected):
    raw=path.read_bytes(); digest=hashlib.sha256(raw).hexdigest()
    assert digest==expected,(path,digest,expected)
    t=raw.decode("utf-8-sig"); m=list(MARK.finditer(t))
    assert len(m)>=2 and m[0][1].upper()=="START" and m[-1][1].upper()=="END",path
    return normal(t[m[0].end():m[-1].start()],VOCAB)

def qualify(examples):
    # Both entire two-slot windows must predate the earliest A/B text edit.
    out=[]
    for ex in examples:
        x,y=ex["good"]
        first=next(i for i,(a,b) in enumerate(zip(x,y,strict=True)) if a!=b)
        if all(4*(s+2)<=first for s,_ in ex["source"]):
            out.append(ex)
    return out

def choose(a):
    tr,_=alice(a.alice)
    other=novel(a.training,a.training_sha)
    alice_n=36 if a.smoke else 256
    held_n=8 if a.smoke else 64
    train=[]
    for j,text in enumerate((tr,other)):
        for i,form in enumerate(FORMS):
            r=mine(text,form,alice_n,611037+103*j+11*i,2 if i!=1 else 3)
            train.extend(qualify(r))
    # Keep only distinct histories/requests in fit; exact external fit overlaps excluded by text.
    train=list({tuple(r["good"]):r for r in train}.values())
    assert len(train)>=(40 if a.smoke else 1000),len(train)
    held={}
    for j,(k,text) in enumerate((("frankenstein",novel(a.frank,a.frank_sha)),("sherlock",novel(a.sherlock,a.sherlock_sha)))):
        for i,form in enumerate(FORMS):
            mine_rows=mine(text,form,held_n,611261+103*j+11*i,2 if i!=1 else 3,
                           history_exclude=tr+"\\n"+other)
            rs=qualify(mine_rows)
            assert len(rs)>=(4 if a.smoke else 24),(k,i,len(rs))
            held[f"{k}/{i}"]=rs
    seen={x for z in train for x in z["good"]}
    assert not seen&{x for rr in held.values() for z in rr for x in z["good"]}
    return train,held

@torch.no_grad()
def capture(m,train):
    data=[]
    for k in range(0,len(train),48):
        rr=train[k:k+48]
        end=max(4*(s+2) for r in rr for s,_ in r["source"])
        x=encode([r["good"][0][:end] for r in rr])
        assert end%4==0
        st=m.prefill(x)
        assert st.commits==end//4
        kv=torch.cat((st.kv.k.transpose(1,2).flatten(2),st.kv.v.transpose(1,2).flatten(2)),-1)
        n=len(rr);ind=torch.tensor([r["source"] for r in rr])
        slots,offs=ind[:,:,0],ind[:,:,1]
        payload=kv[torch.arange(n)[:,None,None],slots[:,:,None]+torch.arange(2)].reshape(2*n,-1)
        qs=torch.tensor([([LET.index(c) for c in r["cue"]]+[26])[:3] for r in rr])
        cue=F.one_hot(qs,27).flatten(1).repeat_interleave(2,0)
        q=torch.cat((cue,F.one_hot(offs.flatten(),4)),1).float()
        # Foil input uses the other real record offset and payload, unchanged current cue.
        both=ids([s for r in rr for s in r["suffix"]])
        data.append((q,payload,both))
    return tuple(torch.cat(z,0) for z in zip(*data))

def loss(z,y):
    per=F.cross_entropy(z.transpose(1,2),y,ignore_index=-100,reduction="none")
    return per.sum(1)/(y!=-100).sum(1)


def fit(net,features,seed,steps):
    q,payload,gold=features
    rg=torch.Generator().manual_seed(seed+24637)
    opt=torch.optim.AdamW(net.parameters(),lr=.0015)
    stats=[]
    for j in range(steps):
        # Include both branches of each sampled history in each batch.
        r=torch.randint(len(gold)//2,(32,),generator=rg)
        i=(2*r[:,None]+torch.arange(2)).flatten()
        other=i^1; y=gold[i]
        source=net(q[i],payload[i])
        foil=net(q[other],payload[other])
        blank=net(q[i],torch.zeros_like(payload[i]))
        nll=loss(source,y)
        r0=torch.arange(len(y))
        eos=(y==26).long().argmax(1)
        stop=F.cross_entropy(source[r0,eos],torch.full_like(eos,26))
        gain=F.relu(.40+nll-loss(foil,y)).mean()
        ablation=F.relu(.20+nll-loss(blank,y)).mean()
        cost=nll.mean()+.40*gain+.20*ablation+.22*stop
        assert torch.isfinite(cost)
        opt.zero_grad(set_to_none=True); cost.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True);opt.step()
        if (j+1)%100==0 or j+1==steps:stats.append([j+1,float(cost.detach()),float(stop.detach())])
    return stats

@torch.no_grad()
def audit(m,head,rows):
    # Independently report which portion of a full-word prediction is wrong.
    from kv_prefix_anchor import step
    y=ids([s for r in rows for s in r["suffix"]])
    prompts=[p for r in rows for p in r["good"]]
    pred=torch.cat([step(m,head,prompts[i:i+32])["word"].argmax(2) for i in range(0,len(prompts),32)])
    eos=(y==26).long()
    eos_pos=eos.argmax(1)
    active=(y>=0)&(y!=26)
    letters=((pred==y)|~active).all(1)
    done=(pred[torch.arange(len(y)),eos_pos]==26)
    row=dict(first=float((pred[:,0]==y[:,0]).float().mean()),
             letters=float(letters.float().mean()),eos=float(done.float().mean()),
             eos_only_fail=float((letters&~done).float().mean()),
             letters_only_fail=float((~letters&done).float().mean()),
             both_fail=float((~letters&~done).float().mean()),
             premature=float(((pred==26)&active).any(1).float().mean()))
    for pos in range(4):
        which=active[:,pos]
        row[f"letter_{pos+1}"]=dict(n=int(which.sum()),acc=float((pred[which,pos]==y[which,pos]).float().mean()) if which.any() else None)
    return row

def evaluate(m,head,held):
    result={}
    for k,rs in held.items():
        print("score",k,file=sys.stderr,flush=True)
        result[k]=run(m,head,rs)
        result[k]["error_decomposition"]=audit(m,head,rs)
    return result

def main(a):
    torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    fit_rows,held=choose(a)
    if a.counts:
        print(json.dumps(dict(fit=len(fit_rows),held={k:len(v) for k,v in held.items()})));return
    a.out.mkdir(parents=True,exist_ok=True)
    m=model(a)
    assert hashlib.sha256(a.head.read_bytes()).hexdigest()=="ad30d8b84dc4bc0512cbf659dd7c752f3dc53381547a2d8dd2f2e8b736d4b9c3"
    head,info=open_read(a.head)
    baseline={k:v.clone() for k,v in head.state_dict().items()}
    if a.capture:
        t=capture(m,fit_rows)
        torch.save(dict(features=t,fit_hash=hashlib.sha256(repr(fit_rows).encode()).hexdigest()),a.out/"features.pt")
        return
    if a.score_baseline:
        old=evaluate(m,head,held)
        print(json.dumps(dict(panels=old,params=sum(p.numel() for p in head.parameters())),separators=(",",":")));return
    cached=torch.load(a.out/"features.pt",weights_only=True,map_location="cpu")
    assert cached["fit_hash"]==hashlib.sha256(repr(fit_rows).encode()).hexdigest()
    t=cached["features"]
    for seed in ((a.only_seed,) if a.only_seed else ((1501,) if a.smoke else SEEDS)):
        torch.manual_seed(seed)
        net=copy.deepcopy(head).eval().requires_grad_(True)
        net.load_state_dict(baseline,strict=True)
        trace=fit(net,t,seed,2 if a.smoke else 450)
        res=evaluate(m,net,held)
        rec=dict(seed=seed,trace=trace,panels=res,params=sum(p.numel() for p in net.parameters()))
        (a.out/f"seed-{seed}.json").write_text(json.dumps(rec,separators=(",",":"))+"\\n")
        if not a.smoke:
            torch.save(dict(format="cue-natural-v1",state_dict=net.state_dict(),threshold=0.,support=0.,alpha=.009,
                   dim=info["dim"],seed=seed),a.out/f"suffix-{seed}.pt")
        print("completed",seed,file=sys.stderr,flush=True)
    print(json.dumps(dict(fit=len(fit_rows),held={k:len(v) for k,v in held.items()},
           fit_hash=cached["fit_hash"],init_hash=hashlib.sha256(a.head.read_bytes()).hexdigest(),torch=torch.__version__,
           smoke=a.smoke),indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("alice","training","frank","sherlock","base","head","out"):p.add_argument(k,type=Path)
    for k in ("training","frank","sherlock"):p.add_argument("--"+k+"-sha",required=True)
    p.add_argument("--counts",action="store_true");p.add_argument("--smoke",action="store_true")
    p.add_argument("--only-seed",type=int,choices=SEEDS)
    p.add_argument("--capture",action="store_true");p.add_argument("--score-baseline",action="store_true")
    main(p.parse_args())
