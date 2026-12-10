"""Naturally observed prefix addressing, two-slot latent decoding, calibrated mixture."""
import argparse, hashlib, json, random, re, sys
from pathlib import Path
from statistics import mean
import torch
from torch import nn
from torch.nn import functional as F
from kv_full_value_localize import Writer
from kv_native_stream_readout import VOCAB, alice, oz, encode
from kv_top2_width import load_export

CTX=192
LET="abcdefghijklmnopqrstuvwxyz"
IDS=torch.tensor([VOCAB.index(c) for c in LET+" "])
WORDS=re.compile(r"[a-z]+")
SEEDS=(1501,1517,1531)
ALPHA=(.009,.02,.05,.10,.20,.35,.50)
THRESH=(0.,.25,.40,.55,.70,.80,.90,.95)
SUPPORT=(0.,.02,.08,.16)

def route(x):
    """Inspect only observed text; return source metadata, never a future label."""
    m=re.search(r"(?:^|[^a-z])([a-z]{2,3})$",x)
    if not m:return None,"no_cue"
    cue=m[1]
    matches=[z for z in WORDS.finditer(x[:-len(cue)]) if z.start()>=8 and z[0].startswith(cue) and len(z[0])>len(cue)]
    if not matches:return None,"absent"
    if len({z[0] for z in matches})!=1:return None,"ambiguous"
    z=matches[-1]; slot,off=divmod(z.start(),4)
    if z.end()>len(x)-32 or len(z[0])+off>8 or len(z[0])>8:return None,"ineligible"
    return (slot,off,len(matches),z[0]),"unique"

def collect(text,seed,exclude=""):
    rng=random.Random(seed); raw=[]; seen=set()
    for m in WORDS.finditer(text):
        word=m[0]; i=m.start()
        if not 3<=len(word)<=8 or i<CTX:continue
        k=2+int(rng.random()<.5 and len(word)>3)
        if k>=len(word):continue
        end=i+k;x=text[end-CTX:end]
        if x in seen or (exclude and x+word[k:] in exclude):continue
        seen.add(x)
        r,reason=route(x)
        tag=("correct" if r[3]==word else "wrong") if r is not None else reason
        raw.append((i,x,word[k:],k,r,tag))
    rng.shuffle(raw)
    return raw

def rows(a):
    tr,ah=alice(a.alice);_,oh=oz(a.oz)
    base=collect(tr,683077)
    pos=[x for x in base if x[-1]=="correct"]; neg=[x for x in base if x[-1]=="wrong"]
    fn=16 if a.smoke else 640
    cn=10 if a.smoke else 160
    tn=8 if a.smoke else 144
    hn=12 if a.smoke else 256
    assert min(len(pos),len(neg))>=fn+cn,(len(pos),len(neg))
    d={"fit":pos[:fn]+neg[:fn],"cal_correct":pos[fn:fn+cn],"cal_wrong":neg[fn:fn+cn]}
    for key,txt,s in (("alice",ah,683179),("oz",oh,683183)):
        rr=collect(txt,s,exclude=tr)
        d[key+"_survey"]=rr[:hn]
        for tag in ("correct","wrong","ambiguous","absent"):
            d[key+"_"+tag]=[x for x in rr if x[-1]==tag][:tn]
            assert len(d[key+"_"+tag])>= (4 if a.smoke else 24),(key,tag,len(d[key+"_"+tag]))
    return d

@torch.no_grad()
def capture(m,data):
    feat=[]
    for i in range(0,len(data),48):
        rr=data[i:i+48];x=encode([r[1] for r in rr]);s=m.prefill(x);t=m.predict(s)
        assert s.commits==CTX//4 and torch.equal(s.previous,x[:,-4:])
        z=torch.cat((s.kv.k.transpose(1,2).flatten(2),s.kv.v.transpose(1,2).flatten(2)),-1)
        idx=torch.tensor([r[4][0] if r[4] is not None else 2 for r in rr])
        off=torch.tensor([r[4][1] if r[4] is not None else 0 for r in rr])
        q=torch.tensor([([LET.index(c) for c in r[1][-r[3]:]]+[26])[:3] for r in rr])
        q=torch.cat((F.one_hot(q,27).flatten(1),F.one_hot(off,4)),1).float()
        p=z[torch.arange(len(rr))[:,None],idx[:,None]+torch.arange(2)].flatten(1)
        # The foil is disjoint and never substitutes the selected last two slots.
        foil=[]
        for row,source in zip(rr,idx.tolist(),strict=True):
            if row[4] is None:
                foil.append(7);continue
            word=row[4][3]
            blocked={j for z in WORDS.finditer(row[1]) if z[0]==word
                     for j in range(z.start()//4,(z.end()+3)//4)}
            candidate=next(k for step in range(2,CTX//4) for k in (source-step,source+step)
                           if 2<=k<CTX//4-2 and not {k,k+1}&blocked)
            foil.append(candidate)
        fo=torch.tensor(foil)
        f=z[torch.arange(len(rr))[:,None],fo[:,None]+torch.arange(2)].flatten(1)
        cnt=torch.tensor([r[4][2] if r[4] is not None else 0 for r in rr]).float()
        feat.append((q,p,f,t.logits[:,0],cnt))
    return tuple(torch.cat(w) for w in zip(*feat))

class Read(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.net=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,160),nn.GELU(),
            nn.Linear(160,144),nn.GELU(),nn.Linear(144,7*27))
    def forward(self,q,kv):
        return self.net(torch.cat((q,kv),1)).reshape(len(q),7,27)

def ids(words):
    return torch.tensor([([LET.index(c) for c in w]+[26]+[-100]*7)[:7] for w in words])

def model(a):
    x=load_export(a.base)
    m=Writer("blend").eval().requires_grad_(False)
    m.load_state_dict({k:v for k,v in x.state_dict().items() if not k.startswith("extra.")},strict=True)
    return m

def fit(head,f,ds,seed,steps):
    q,v,_,_,_=f
    ys=ids([r[4][3][r[3]:] for r in ds])
    rng=torch.Generator().manual_seed(seed+611959)
    opt=torch.optim.AdamW(head.parameters(),lr=.0025)
    points=[]
    for j in range(steps):
        i=torch.randint(len(ys),(64,),generator=rng)
        z=head(q[i],v[i])
        loc=head(q[i],torch.zeros_like(v[i]))
        loss=F.cross_entropy(z.transpose(1,2),ys[i])+.25*F.cross_entropy(loc.transpose(1,2),ys[i])
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(),3.,error_if_nonfinite=True);opt.step()
        if (j+1)%50==0 or j+1==steps:points.append([j+1,float(loss.detach())])
    return points

@torch.no_grad()
def observations(head,f,rows):
    q,kv,foil,b,c=f
    w=head(q,kv); fr=head(q,foil); local=head(q,torch.zeros_like(kv))
    prob=w[:,0].softmax(1)
    bp=b.softmax(1)
    choice=prob.argmax(1); certainty=prob.amax(1)
    bg=bp[torch.arange(len(w)),IDS[choice]]
    result=dict(base=bp,reader=prob,confidence=certainty,support=bg,valid=torch.tensor([r[4] is not None for r in rows]))
    return result,(w,fr,local)

def decide(obs,t,u,alpha):
    b=obs["base"];p=torch.zeros_like(b);p[:,IDS]=obs["reader"]
    ok=obs["valid"]&(obs["confidence"]>=t)&(obs["support"]>=u)&(alpha>0)
    out=torch.where(ok[:,None],(1-alpha)*b+alpha*p,b)
    return out,ok

def score(obs,rows,t,u,alpha):
    y=IDS[ids([r[2] for r in rows])[:,0]]
    mix,ok=decide(obs,t,u,alpha); r=torch.arange(len(y))
    assert torch.equal(mix[~ok],obs["base"][~ok])
    before=-obs["base"][r,y].clamp_min(1e-20).log()
    after=-mix[r,y].clamp_min(1e-20).log()
    return dict(gain=float((before-after).mean()),act=float(ok.float().mean()),
                base=float(before.mean()),nll=float(after.mean()),nll_rows=after.tolist(),
                off_rows=before.tolist(),active_rows=ok.tolist())

def calibration(pp,np,data):
    found=[]
    for t in THRESH:
        for u in SUPPORT:
            for a in ALPHA:
                p=score(pp,data["cal_correct"],t,u,a)
                n=score(np,data["cal_wrong"],t,u,a)
                if n["gain"]>=-.01 and p["act"]>=.10:
                    found.append((p["gain"],n["gain"],a,t,u,p["act"]))
    if not found:return 1e6,1e6,0.
    _,_,a,t,u,_=max(found);return t,u,a

def held_test(head,capt,ds,t,u,a):
    ob,ws=observations(head,capt,ds)
    result=score(ob,ds,t,u,a)
    if ds[0][-1]=="correct" and all(r[-1]=="correct" for r in ds):
        y=ids([r[2] for r in ds])
        em=lambda z:float(((z.argmax(2)==y)|(y==-100)).all(1).float().mean())
        result["full_suffix_exact_source_foil_zero"]=[em(z) for z in ws]
    return result

def main(a):
    torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    data=rows(a)
    if a.counts:
        print(json.dumps({k:len(v) for k,v in data.items()}));return
    a.out.mkdir(parents=True,exist_ok=True)
    h=hashlib.sha256(repr(sorted(data.items())).encode()).hexdigest()
    cache=a.out/"captures.pt"
    if a.capture:
        m=model(a)
        # Survey and stress panels overlap; use one capture per observed string in each split.
        unique={r[1]:r for rr in data.values() for r in rr}
        uu=list(unique.values())
        fp=capture(m,uu)
        lookup={r[1]:i for i,r in enumerate(uu)}
        feats={k:tuple(x[[lookup[r[1]] for r in rr]] for x in fp) for k,rr in data.items()}
        torch.save(dict(sha=h,feats=feats),cache);return
    saved=torch.load(cache,map_location="cpu",weights_only=True);assert saved["sha"]==h
    f=saved["feats"]; report=[]
    for seed in (SEEDS[:1] if a.smoke else SEEDS):
        torch.manual_seed(seed)
        head=Read(f["fit"][0].size(1)+f["fit"][1].size(1)).eval()
        trace=fit(head,f["fit"],data["fit"],seed,2 if a.smoke else 400)
        pp,_=observations(head,f["cal_correct"],data["cal_correct"])
        np,_=observations(head,f["cal_wrong"],data["cal_wrong"])
        t,u,alpha=calibration(pp,np,data)
        scores={k:held_test(head,f[k],rr,t,u,alpha) for k,rr in data.items() if k!="fit"}
        floor={k:held_test(head,f[k],rr,0,0,.009) for k,rr in data.items() if k not in ("fit","cal_correct","cal_wrong")}
        raw={k:held_test(head,f[k],rr,0,0,.20) for k,rr in data.items() if k not in ("fit","cal_correct","cal_wrong")}
        rec=dict(seed=seed,params=sum(x.numel() for x in head.parameters()),trace=trace,threshold=t,support=u,alpha=alpha,scores=scores,capped=floor,naive=raw)
        report.append(seed)
        (a.out/f"seed-{seed}.json").write_text(json.dumps(rec,separators=(",",":"),allow_nan=False)+"\n")
        if not a.smoke:
            torch.save(dict(format="cue-natural-v1",state_dict=head.state_dict(),threshold=t,support=u,alpha=alpha,
                       dim=f["fit"][0].size(1)+f["fit"][1].size(1),seed=seed),a.out/f"cue-{seed}.pt")
        print("done",seed,file=sys.stderr,flush=True)
    print(json.dumps(dict(data_sha=h,base_sha=hashlib.sha256(a.base.read_bytes()).hexdigest(),
          ids={k:[r[0] for r in v] for k,v in data.items()},counts={k:len(v) for k,v in data.items()},
          seeds=report,smoke=a.smoke),indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("alice","oz","base","out"):p.add_argument(k,type=Path)
    p.add_argument("--capture",action="store_true");p.add_argument("--counts",action="store_true")
    p.add_argument("--smoke",action="store_true");main(p.parse_args())
