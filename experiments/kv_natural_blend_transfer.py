"""Natural-prose paired writer and full-span readout assay."""
import argparse, hashlib, json, random, re, sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from kv_full_value_localize import Writer
from kv_native_stream_readout import VOCAB, alice, oz, encode
from kv_top2_transfer import lambada
from kv_top2_width import load_export

CTX=128
WORD=re.compile(r"(?<![a-z])[a-z]{3,8}(?![a-z])")
ABC="abcdefghijklmnopqrstuvwxyz"
IDS=torch.tensor([VOCAB.index(c) for c in ABC])
POLICIES=("native","blend")
SEEDS=(1501,1517,1531)

def address(x,y):
    found=list(re.finditer(r"(?<![a-z])"+y+r"(?![a-z])",x))
    if not found: return (-1,-1,-1)
    if any(m.start()<8 or m.end()>CTX-40 for m in found): return None
    src,off=divmod(found[-1].start(),4)
    if off+len(y)>8: return None
    used={s for m in found for s in range(m.start()//4,(m.end()+3)//4)}
    def legal(i):
        return 2<=i<22 and not set((i,i+1))&used and x[4*i+off] in ABC and x[4*i+off]!=y[0]
    foil=next((i for j in range(1,7) for i in (src-j,src+j) if legal(i)),None)
    return (src,foil,off) if foil is not None else None

def book(text,n,seed,repeat,exclude=""):
    rng=random.Random(seed); matches=list(WORD.finditer(text));rng.shuffle(matches)
    out=[]; seen=set()
    for m in matches:
        y=m[0]; x=text[max(0,m.start()-CTX):m.start()]
        if len(x)!=CTX or x in seen or (exclude and x+y in exclude):continue
        tag=address(x,y)
        if tag is None or (tag[0]>=0)!=repeat:continue
        seen.add(x);out.append((m.start(),x,y,*tag))
        if len(out)==n:break
    return out

def records(a):
    tr,ah=alice(a.alice); _,oh=oz(a.oz)
    fit=12 if a.smoke else 384; held=8 if a.smoke else 128
    d={}
    for k,t,n,s,ex in (("training",tr,fit,190972,""),("alice",ah,held,190974,tr),("oz",oh,held,190976,tr)):
        d[k]=book(t,n,s,True,ex)
        d[k+"_no_repeat"]=book(t,n,s+1,False,ex)
    prior,_=lambada(a.lambada); d["lambada"]=[]
    for i,x,y in prior:
        if not WORD.fullmatch(y):continue
        x=x[-CTX:]; addr=address(x,y)
        if addr is not None and addr[0]>=0 and x+y not in tr:d["lambada"].append((i,x,y,*addr))
    if a.smoke:d["lambada"]=d["lambada"][:8]
    assert min(map(len,d.values()))>=6 and (a.smoke or min(map(len,d.values()))>=24)
    assert not {v[0] for v in d["training"]}&{v[0] for v in d["training_no_repeat"]}
    assert not {v[1] for v in d["training"]}&{v[1] for k in ("alice","oz","lambada") for v in d[k]}
    return d

@torch.no_grad()
def snapshot(m,rows):
    all_=[]
    for i in range(0,len(rows),48):
        x=encode([r[1] for r in rows[i:i+48]])
        s=m.prefill(x); d=m.predict(s)
        assert s.commits==32 and torch.equal(s.previous,x[:,-4:])
        z=torch.cat((s.kv.k.transpose(1,2).flatten(2),s.kv.v.transpose(1,2).flatten(2)),-1)[:,:-2]
        pairs=torch.cat((z[:,:-1],z[:,1:]),2)
        h=torch.cat((d.token_hidden[:,0],m.embed(s.previous).flatten(1)),1)
        all_.append((h,pairs,d.logits[:,0]))
    return tuple(torch.cat(v) for v in zip(*all_))

def label(rows):
    val=[([ABC.index(c) for c in r[2]]+[26]+[-100]*8)[:9] for r in rows]
    return torch.tensor(val),torch.tensor([r[3] for r in rows]),torch.tensor([r[4] for r in rows])

class Head(nn.Module):
    def __init__(self,h,d):
        super().__init__()
        self.q=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,64))
        self.k=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,96),nn.GELU(),nn.Linear(96,64))
        self.read=nn.Sequential(nn.LayerNorm(h+d),nn.Linear(h+d,128),nn.GELU(),nn.Linear(128,9*27))
        self.gate=nn.Sequential(nn.Linear(h+1,48),nn.GELU(),nn.Linear(48,1))
        self.next=nn.Linear(128,26)
        nn.init.zeros_(self.next.weight);nn.init.zeros_(self.next.bias)
    def choose(self,f):
        h,z,_=f
        q=F.normalize(self.q(h),dim=-1)
        k=F.normalize(self.k(z),dim=-1)
        s=(k*q[:,None]).sum(-1)*8
        return s,self.gate(torch.cat((h,s.amax(1,keepdim=True)),1))[:,0]
    def emit(self,h,z,b):
        q=self.read[:-1](torch.cat((h,z),1))
        w=self.read[-1](q).reshape(len(h),9,27)
        new=b.clone()
        new[:,IDS]=new[:,IDS]+self.next(q)
        return w,new

def take(f,where):
    return f[1][torch.arange(len(where)),where]

def loss(z,y):
    return F.cross_entropy(z.transpose(1,2),y,ignore_index=-100,reduction="none").sum(1)/(y!=-100).sum(1)

def batch(f,i):
    return tuple(z[i] for z in f)

def fit(head,sets,rows,seed,steps):
    y,src,foil=label(rows["training"])
    neg,_,_=label(rows["training_no_repeat"])
    rng=torch.Generator().manual_seed(seed+219733)
    opt=torch.optim.AdamW(head.parameters(),lr=.002)
    trace=[]; hsh=hashlib.sha256()
    for j in range(steps):
        i=torch.randint(len(y),(48,),generator=rng); n=torch.randint(len(neg),(48,),generator=rng)
        hsh.update((",".join(map(str,(*i.tolist(),*n.tolist())))+";").encode())
        arms=[]
        for wid in POLICIES:
            f=batch(sets[wid]["training"],i); g=batch(sets[wid]["training_no_repeat"],n)
            s,gate=head.choose(f); ns,ng=head.choose(g)
            h,_,b=f
            tr,z=head.emit(h,take(f,src[i]),b)
            fr,_=head.emit(h,take(f,foil[i]),b)
            lr,lz=head.emit(h,take(f,s.argmax(1)),b)
            loc,_=head.emit(h,torch.zeros_like(take(f,src[i])),b)
            _,nz=head.emit(g[0],take(g,ns.argmax(1)),g[2])
            tl=loss(tr,y[i]); fl=loss(fr,y[i])
            py=IDS[y[i,0]]
            valid=s.argmax(1)==src[i]
            sup=tl.mean()+.4*F.relu(.25+tl-fl).mean()+.3*loss(loc,y[i]).mean()
            if valid.any():
                sup=sup+.25*loss(lr[valid],y[i][valid]).mean()+.25*F.cross_entropy(lz[valid],py[valid])
            arms.append(sup+.5*F.cross_entropy(s,src[i])+.6*F.cross_entropy(z,py)+
                        .25*(F.softplus(-gate).mean()+F.softplus(ng).mean())+.15*F.mse_loss(nz,g[2]))
        total=torch.stack(arms).mean()
        assert torch.isfinite(total)
        opt.zero_grad(set_to_none=True);total.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(),3.,error_if_nonfinite=True);opt.step()
        if (j+1)%50==0 or j+1==steps:trace.append([j+1,float(total.detach())])
    return trace,hsh.hexdigest()

def measure(word,logits,gold):
    y=IDS[gold[:,0]]
    exact=None if word is None else ((word.argmax(2)==gold)|(gold==-100)).all(1).tolist()
    return dict(first_nll=(-logits.log_softmax(1)[torch.arange(len(y)),y]).tolist(),
                first_ok=(logits.argmax(1)==y).tolist(),word_nll=loss(word,gold).tolist() if word is not None else None,
                exact=exact)

@torch.no_grad()
def evaluate(head,pair,rows):
    y,src,foil=label(rows)
    positive=bool((src>=0).all());out={}
    for wid in POLICIES:
        f=pair[wid]; other=pair["blend" if wid=="native" else "native"]
        h,k,b=f
        score,gate=head.choose(f);ix=score.argmax(1)
        live_w,lz=head.emit(h,take(f,ix),b)
        loc,localz=head.emit(h,torch.zeros_like(take(f,ix)),b)
        z=torch.where(gate[:,None]>=0,lz,b)
        record=dict(off=measure(None,b,y),local=measure(loc,localz,y),always=measure(live_w,lz,y),live=measure(None,z,y))
        if positive:
            for tag,slots in (("source",take(f,src)),("foil",take(f,foil)),
                              ("source_other_writer",take(other,src)),("foil_other_writer",take(other,foil))):
                w,q=head.emit(h,slots,b);record[tag]=measure(w,q,y)
        out[wid]=dict(modes=record,active=(gate>=0).tolist(),hit=(ix==src).tolist(),selected=ix.tolist())
    return out

def main(a):
    torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    data=records(a); h=hashlib.sha256(repr(sorted(data.items())).encode()).hexdigest()
    if a.capture:
        m=Writer(a.capture).eval().requires_grad_(False)
        src=load_export(a.model)
        m.load_state_dict({k:v for k,v in src.state_dict().items() if not k.startswith("extra.")},strict=True)
        f={}
        for k,rows in data.items():
            f[k]=snapshot(m,rows);print(a.capture,k,len(rows),file=sys.stderr,flush=True)
        torch.save(dict(rows_sha=h,owner=a.capture,features=f),a.cache/f"{a.capture}.pt");return
    sets={}
    for wid in POLICIES:
        f=torch.load(a.cache/f"{wid}.pt",weights_only=True,map_location="cpu")
        assert f["rows_sha"]==h and f["owner"]==wid
        sets[wid]=f["features"]
    t=sets["native"]["training"]
    ans=[]
    for seed in (SEEDS[:1] if a.smoke else SEEDS):
        torch.manual_seed(seed)
        head=Head(t[0].size(1),t[1].size(-1)).eval()
        trace,sha=fit(head,sets,data,seed,2 if a.smoke else 350)
        scores={k:evaluate(head,{wid:sets[wid][k] for wid in sets},rows)
                for k,rows in data.items() if not k.startswith("training")}
        ans.append(dict(seed=seed,params=sum(p.numel() for p in head.parameters()),trace=trace,fit_index_sha=sha,scores=scores))
        print("trained",seed,file=sys.stderr,flush=True)
    meta={k:dict(ids=[r[0] for r in rows],source_offsets=[r[5] for r in rows],
                 word_lengths=[len(r[2]) for r in rows],source_slots=[r[3] for r in rows],foil_slots=[r[4] for r in rows])
          for k,rows in data.items()}
    print(json.dumps(dict(data_sha=h,model_sha=hashlib.sha256(a.model.read_bytes()).hexdigest(),torch=torch.__version__,
                         metadata=meta,runs=ans,smoke=a.smoke),separators=(',',':'),allow_nan=False))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("alice","oz","lambada","model","cache"):p.add_argument(k,type=Path)
    p.add_argument("--capture",choices=POLICIES)
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())
