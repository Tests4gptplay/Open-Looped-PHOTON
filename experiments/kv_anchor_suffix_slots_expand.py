"""Continue literal slot inversion using more natural character supervision."""
import argparse, hashlib, json
from pathlib import Path
import torch
from kv_anchor_suffix_slots import Tokens, Read, capture, fit
from kv_anchor_suffix_tune import FORMS, SEEDS, qualify, novel, evaluate
from kv_natural_prefix_address import model
from kv_natural_prefix_optin import open_read
from kv_native_stream_readout import windows
from kv_prefix_anchor_counterfactual import mine

PINS={"wuthering":"e533fe750589f0421d5d744576315f5c2b9b0d69e981179ea0551bbf134c5e02",
      "musketeers":"1682d060845717283d22462d1d884f79c2741ecdba3cfe5ceed700602ccf0e75",
      "carol":"8c36b93723d454982df045ec0efdf2664e5a48e6b5e2f670e883575f75ad0cc8",
      "anne":"89a5e9fb2e0bb44562a969785385366f94e1da736aebee7d9cdf459eb0b5f9f6"}

def data(a):
    txt={k:novel(getattr(a,k),v) for k,v in PINS.items()}
    tr=[]
    for i,k in enumerate(("wuthering","musketeers")):
        tr+=windows(txt[k],24 if a.smoke else 448,128,664097+19*i)
    held={}
    for j,k in enumerate(("carol","anne")):
        for i,f in enumerate(FORMS):
            rows=qualify(mine(txt[k],f,8 if a.smoke else 64,664127+j*103+i*13,2 if i!=1 else 3,
                              history_exclude=txt["wuthering"]+" "+txt["musketeers"]))
            assert len(rows)>=(4 if a.smoke else 24),(k,i,len(rows))
            held[f"{k}/{i}"]=rows
    return tr,held

def main(a):
    torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    train,held=data(a)
    if a.counts:
        print(json.dumps(dict(carriers=len(train),held={k:len(v) for k,v in held.items()})));return
    m=model(a)
    assert hashlib.sha256(a.head.read_bytes()).hexdigest()=="f42e68e13dae788973a7945669e3e02517c03eb4ef23f5650433b85d9e867f79"
    prior,info=open_read(a.head)
    a.out.mkdir(parents=True,exist_ok=True)
    if a.capture:
        bef=torch.load(a.old_cache,map_location="cpu",weights_only=True)
        x=capture(m,train)
        y=tuple(torch.cat((u,v)) for u,v in zip(bef["features"],x,strict=True))
        torch.save(dict(features=y,extra_hash=hashlib.sha256(repr(train).encode()).hexdigest(),
              old_fit_hash=bef["fit_hash"]),a.out/"more.pt")
        return
    seed=a.seed
    if a.prior_only:
        result=evaluate(m,prior,held)
        print(json.dumps(dict(panels=result),separators=(",",":")));return
    old=a.old_weights/f"positions-{seed}.pt"
    c=torch.load(old,map_location="cpu",weights_only=True)
    assert c["format"]=="anchor-absolute-slot-v1" and c["seed"]==seed
    tokens=Tokens(c["slot_dim"]).eval()
    tokens.load_state_dict({k[6:]:v for k,v in c["state_dict"].items() if k.startswith("slots.")},strict=True)
    if a.old_positions:
        result=evaluate(m,Read(prior,tokens).eval(),held)
        print(json.dumps(dict(panels=result,seed=seed,old_sha=hashlib.sha256(old.read_bytes()).hexdigest()),separators=(",",":")));return
    d=torch.load(a.out/"more.pt",map_location="cpu",weights_only=True)
    assert d["extra_hash"]==hashlib.sha256(repr(train).encode()).hexdigest()
    same_data=torch.load(a.old_cache,map_location="cpu",weights_only=True) if a.same_data else None
    if same_data is not None: assert same_data["fit_hash"]==d["old_fit_hash"]
    actual=same_data["features"] if same_data is not None else d["features"]
    arm="fixed-data" if a.same_data else "expanded"
    trace=fit(tokens,actual,seed+8801,2 if a.smoke else 1100)
    r=Read(prior,tokens).eval()
    panels=evaluate(m,r,held)
    if not a.smoke:
        torch.save(dict(format="anchor-absolute-slot-v1",state_dict=r.state_dict(),slot_dim=c["slot_dim"],
                        prior_dim=info["dim"],seed=seed,alpha=.009),a.out/f"{arm}-{seed}.pt")
    print(json.dumps(dict(panels=panels,seed=seed,arm=arm,trace=trace,trainable=sum(x.numel() for x in tokens.parameters()),
          windows=len(actual[0]),old_fit_hash=d["old_fit_hash"],extra_hash=d["extra_hash"],
          old_sha=hashlib.sha256(old.read_bytes()).hexdigest()),separators=(",",":")))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("wuthering","musketeers","carol","anne","base","head","old_cache","old_weights","out"):
        p.add_argument(k,type=Path)
    for k in ("counts","capture","prior-only","old-positions","same-data","smoke"):p.add_argument("--"+k,action="store_true")
    p.add_argument("--seed",type=int,choices=SEEDS,default=1501)
    main(p.parse_args())
