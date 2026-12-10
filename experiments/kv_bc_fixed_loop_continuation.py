"""Fixed-depth B/C comparison using each native live generator, without an extra reader."""
import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from statistics import median
import torch
from torch.nn import functional as F
from kv_anchor_suffix_tune import novel
from kv_native_stream_readout import VOCAB, alice, encode, windows
from looped_photon_v08_c import load_arm

DEPTH=2
SEEDS=(7407,7417,7433)
KEY=torch.tensor([VOCAB.index(x) for x in "2468"])
VAL=torch.tensor([VOCAB.index(x) for x in "aeio"])
EOS=VOCAB.index(".")
SPACE=VOCAB.index(" ")
QUESTION=VOCAB.index("?")
LET="abcdefghijklmnopqrstuvwxyz"
WORDS=re.compile(r"(?<![a-z])[a-z]{4,11}(?![a-z])")

def typed(x,rng,include=False):
    n,w=x.shape
    r=torch.arange(n)
    a=1+torch.randint(2,(n,),generator=rng)
    b=torch.full_like(a,w//4-3)
    assert (a+1<b).all()
    key=torch.rand(n,4,generator=rng).argsort(1)[:,:3]
    vals=torch.randint(4,(n,2),generator=rng)
    near=torch.randint(4,(n,2),generator=rng)
    # Randomized distinct values, controlled identically across variants and arms.
    near[:,0]=torch.where(vals[:,0]==near[:,0],(near[:,0]+1)%4,near[:,0])
    frame=x.clone()
    frame[torch.isin(frame,KEY)]=SPACE
    def record(at,k,v):
        tmp=encode([":2;a :;a"]*n)
        tmp[:,1]=KEY[k]
        tmp[:,[3,7]]=VAL[v]
        frame[r[:,None],4*at[:,None]+torch.arange(8)]=tmp
    lookup=key[:,0].clone()
    record(a,key[:,0],vals);record(b,key[:,1],near)
    frame[:,-4:]=torch.stack((torch.full_like(lookup,SPACE),torch.full_like(lookup,QUESTION),KEY[lookup],torch.full_like(lookup,QUESTION)),1)
    y=torch.cat((VAL[vals],torch.full((n,1),EOS,dtype=torch.long)),1)
    if not include:
        # One eighth of the synthetic training rows is an explicit missing-key request.
        missing=torch.rand(n,generator=rng)<.125
        frame[missing,-2]=KEY[key[missing,2]]
        y[missing]=torch.tensor([EOS,SPACE,SPACE])
        return frame,y
    new=vals.clone();new[:,0]=(new[:,0]+torch.randint(1,4,(n,),generator=rng))%4
    new[:,1]=(new[:,1]+torch.randint(1,4,(n,),generator=rng))%4
    cf=frame.clone()
    cf[r[:,None],4*a[:,None]+torch.tensor([3,7])]=VAL[new]
    yy=torch.cat((VAL[new],torch.full((n,1),EOS,dtype=torch.long)),1)
    dec=frame.clone()
    dec[r,4*b+7]=VAL[(near[:,1]+1)%4]
    absent=frame.clone();absent[:,-2]=KEY[key[:,2]]
    assert torch.equal(frame[:,-16:],cf[:,-16:]) and (frame!=cf).sum(1).eq(2).all()
    assert (frame!=dec).sum(1).eq(1).all() and torch.equal(frame[:,-4:],dec[:,-4:])
    return frame,cf,dec,absent,y,yy

def evidence(text,seed,n,width=128):
    import random
    rg=random.Random(seed)
    matches=list(WORDS.finditer(text));rg.shuffle(matches)
    alternatives={}
    for word in WORDS.findall(text):
        alternatives.setdefault((len(word),word[:2]),set()).add(word)
    pool={k:sorted(v) for k,v in alternatives.items()}
    result=[];seen=set()
    for m in matches:
        w=m[0]
        cut=m.start()+2; p=text[max(0,cut-width):cut]
        if len(p)!=width or p in seen:continue
        found=list(re.finditer(r"(?<![a-z])"+w+r"(?![a-z])",p))
        if len(found)!=1:continue
        f=found[0]
        if f.start()<8 or f.end()>width-40:continue
        options=[x for x in pool[len(w),w[:2]] if x[2]!=w[2] and x not in p]
        if not options:continue
        foil=rg.choice(options);q=p[:f.start()]+foil+p[f.end():]
        if w in q:continue
        assert len(q)==len(p) and q[-32:]==p[-32:] and w not in q
        result.append((m.start(),p,q,w[2:],foil[2:]))
        seen.add(p)
        if len(result)==n:break
    return result


@torch.no_grad()
def greedy(m,x,limit):
    first=[]
    out=[]
    for batch in x.split(32):
        s=m.prefill(batch); tokens=[]
        for j in range(limit):
            d=m.predict(s)
            if j==0:first.append(d.logits[:,0])
            tok=d.logits.argmax(2)
            tokens.append(tok);s=m.accept(s,d,tok)
        out.append(torch.cat(tokens,1))
    return torch.cat(first),torch.cat(out)

def avg(x):
    return float(x.float().mean())

@torch.no_grad()
def prose(m,text,n,seed):
    rows=windows(text,n,72,seed)
    x=encode(rows); y=x[:,64:]
    logits,pred=greedy(m,x[:,:64],8)
    st=logits.log_softmax(1)
    losses=-st[torch.arange(len(y)),y[:,0]]
    ok=pred==y
    return dict(rows=n,nll=avg(losses),first_accuracy=avg(ok[:,0]),
                longest_prefix=avg(ok.long().cumprod(1).sum(1)),exact_eight=avg(ok.all(1)),loss_rows=losses.tolist(),
                prefix_rows=ok.long().cumprod(1).sum(1).tolist())

@torch.no_grad()
def natural_counterfactual(m,records):
    a,b=(encode([r[x] for r in records]) for x in (1,2))
    ys=[r[3] for r in records]; zs=[r[4] for r in records]
    width=max(map(len,ys))
    g=encode([v.ljust(width) for v in ys]);f=encode([v.ljust(width) for v in zs])
    sizes=torch.tensor([len(w) for w in ys])
    mask=torch.arange(width)[None,:]<sizes[:,None]
    d,x=greedy(m,a,width);e,y=greedy(m,b,width)
    idx=torch.arange(len(ys))
    oa=-d.log_softmax(1)[idx,g[:,0]];ta=-e.log_softmax(1)[idx,g[:,0]]
    ob=-e.log_softmax(1)[idx,f[:,0]];tb=-d.log_softmax(1)[idx,f[:,0]]
    signal=(ta-oa+tb-ob)/2
    return dict(rows=len(records),first_true_nll=avg(oa),paired_signal=avg(signal),
        exact_true=avg(((x==g)|~mask).all(1)),exact_changed=avg(((y==f)|~mask).all(1)),
        both_suffix_exact=avg(((x==g)|~mask).all(1)&((y==f)|~mask).all(1)),
        first_both_exact=avg((x[:,0]==g[:,0])&(y[:,0]==f[:,0])),
        first_changed=avg(x[:,0]!=y[:,0]),pair_signals=signal.tolist(),ids=[r[0] for r in records])

@torch.no_grad()
def coded(m,text,n,w,seed):
    base=encode(windows(text,n,w,seed))
    x,cf,dec,absent,y,yy=typed(base,torch.Generator().manual_seed(seed+99),True)
    logits,pred=greedy(m,torch.cat((x,cf,dec,absent)),3)
    a,b,c,d=pred.split(n,0)
    r=torch.arange(n); log=logits.log_softmax(1)
    before=-log[r,y[:,0]]; after=-log[n+r,y[:,0]]
    backward=-log[r,yy[:,0]]; swapped=-log[n+r,yy[:,0]]
    ok=(a==y).all(1);other=(b==yy).all(1)
    signal=(after-before+backward-swapped)/2
    return dict(rows=n,context=w,exact=avg(ok),both_exact=avg(ok&other),first_both=avg((a[:,0]==y[:,0])&(b[:,0]==yy[:,0])),
        decoy_did_not_change=avg((a==c).all(1)),decoy_preserved_correct=avg(ok&(c==y).all(1)),
        missing_first_stop=avg(d[:,0]==EOS),paired_signal=avg(signal),pair_signals=signal.tolist(),
        model_free_first_change=avg(a[:,0]!=b[:,0]),exact_rows=(ok&other).tolist())

def dataset(a):
    tr,_=alice(a.alice)
    ex=novel(a.other_train,a.train_sha)
    war=novel(a.war,a.war_sha); kidnapped=novel(a.kidnapped,a.kid_sha)
    count=8 if a.smoke else 96
    held={}
    for j,(name,t) in enumerate((("war",war),("kidnapped",kidnapped))):
        proofs=evidence(t,385719+11*j,count)
        assert len(proofs)==count,(name,len(proofs))
        assert not any(p+s in tr or p+s in ex for _,p,_,s,_ in proofs)
        held[name]=(t,proofs)
    return encode([tr+" "+ex])[0],held

def fit(m,data,seed,steps):
    rng=torch.Generator().manual_seed(seed+285191)
    sha=hashlib.sha256(); trace=[]; targets=0
    opt=torch.optim.AdamW(m.parameters(),lr=.0018)
    start=time.monotonic();m.train()
    for j in range(steps):
        syn=j%3==2; width=32+8*((j//3)%2) if syn else 16
        new=3 if syn else 8
        offset=torch.randint(len(data)-width-new+1,(8,),generator=rng)
        x=data[offset[:,None]+torch.arange(width+new)[None,:]]
        p,y=typed(x[:,:width],rng) if syn else (x[:,:width],x[:,width:])
        sha.update(bytes(p.flatten().tolist())+bytes(y.flatten().tolist()))
        targets+=y.numel()
        logits,_=m.score(p,y)
        loss=F.cross_entropy(logits.flatten(0,1),y.flatten())
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),2.,error_if_nonfinite=True);opt.step()
        if (j+1)%60==0 or j+1==steps:
            trace.append([j+1,float(loss.detach()),"typed" if syn else "prose"])
            print("C" if m.write else "B",seed,trace[-1],file=sys.stderr,flush=True)
    took=time.monotonic()-start
    return dict(trace=trace,training_data_sha=sha.hexdigest(),target_characters=targets,steps=steps,train_seconds=took)

@torch.no_grad()
def eval_all(m,held,smoke):
    m.eval()
    size=8 if smoke else 160
    count=8 if smoke else 96
    ret={}
    for j,(name,(text,records)) in enumerate(held.items()):
        ret[name]=dict(prose=prose(m,text,size,723831+17*j),remote=evidence_checked(m,records),
                  typed40=coded(m,text,count,40,723841+17*j),typed64=coded(m,text,count,64,723847+17*j))
    return ret

def evidence_checked(m,records):
    return natural_counterfactual(m,records)

@torch.no_grad()
def time_inference(m,text):
    prompt=encode(windows(text,8,64,618251))
    m.generate(prompt,8)
    r=[]
    for i in range(5):
        t=time.monotonic();m.generate(prompt,8);r.append((time.monotonic()-t)/len(prompt)/8*1000)
    return r

@torch.no_grad()
def invariants(m,text):
    x=encode(windows(text,4,31,648071))
    y,o,e,_=m.generate(x,8);z,s=m.score(x,y)
    assert torch.equal(o,z) and torch.equal(e.kv.k,s.kv.k) and torch.equal(e.kv.v,s.kv.v)
    v=y.clone();v[:,1:]=(v[:,1:]+1)%len(VOCAB)
    alt,_=m.score(x,v)
    assert torch.equal(o[:,:2],alt[:,:2])
    return dict(replay_exact=True,future_causal=True)

def main(a):
    torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    train,held=dataset(a)
    if a.counts:
        print(json.dumps({k:len(v[1]) for k,v in held.items()}));return
    m=load_arm(a.arm,a.base);assert m.depth==DEPTH
    m.requires_grad_(True)
    init=hashlib.sha256()
    for k,t in m.state_dict().items():
        init.update(k.encode());init.update(bytes(t.contiguous().reshape(-1).view(torch.uint8).tolist()))
    started=init.hexdigest()
    if a.zero:
        out=dict(arm=a.arm,seed=a.seed,init_sha=started,depth=m.depth,zero=eval_all(m,held,a.smoke))
    else:
        trained=fit(m,train,a.seed,2 if a.smoke else 360)
        out=dict(arm=a.arm,seed=a.seed,init_sha=started,depth=m.depth,params=sum(p.numel() for p in m.parameters()),
           trained=trained,held=eval_all(m,held,a.smoke),contract=invariants(m,held["war"][0]),
           torch=torch.__version__,smoke=a.smoke)
        if a.timing:
            out["inference_ms_each_generated_character_including_prefill"]=time_inference(m,held["war"][0])
        if a.save:
            torch.save(dict(format="bc-matched-continuation-v1",arm=a.arm,seed=a.seed,
                base_sha=hashlib.sha256(a.base.read_bytes()).hexdigest(),depth=m.depth,state_dict=m.state_dict()),a.save)
    print(json.dumps(out,separators=(",",":"),allow_nan=False))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("alice","other_train","war","kidnapped","base"):p.add_argument(k,type=Path)
    for k in ("train","war","kid"):p.add_argument("--"+k+"-sha",required=True)
    p.add_argument("--arm",choices=("B","C"),required=True)
    p.add_argument("--seed",type=int,choices=SEEDS,default=7407)
    for k in ("counts","zero","smoke","timing"):p.add_argument("--"+k,action="store_true")
    p.add_argument("--save",type=Path)
    main(p.parse_args())
