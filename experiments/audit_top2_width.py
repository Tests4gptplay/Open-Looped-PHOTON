"""Independent inference audit of the two released seed-1501 readers (no fitting)."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random
import re
from statistics import mean

import torch
from torch.nn import functional as F

from kv_capacity_width import Wide
from kv_native_stream_readout import VOCAB, alice, oz, encode
from generate import normal
from kv_top2_width import load_export

PIN="4aa8d02cd17c719165fc8a7887fddd641f43fcafa4b1c806ca8abc31fabdb226"
WORD=re.compile(r"(?<![a-z])[a-z]{4,12}(?![a-z])")


def recover_book(text,ids,repeat,train):
    out=[]
    for i in ids:
        hit=WORD.match(text,i)
        assert hit is not None and hit.start()==i and not (i and text[i-1] in "abcdefghijklmnopqrstuvwxyz")
        x=text[i-256:i]; y=hit[0]
        assert len(x)==256 and x+y not in train
        prev=list(re.finditer(r"(?<![a-z])"+y+r"(?![a-z])",x))
        if repeat:
            assert prev and all(q.start()>=16 and q.end()<=216 for q in prev)
        else:
            assert not prev
        out.append(make_row(x,y,prev) if repeat else (x,y,-1,-1))
    return out


def make_row(x,y,prev):
    a,b=divmod(prev[-1].start(),4)
    used={i for q in re.finditer(r"(?<![a-z])"+y+r"(?![a-z])",x)
          for i in range(q.start()//4,(q.end()+3)//4)}
    candidates=[j for delta in range(1,5) for j in (a-delta,a+delta)
                if 4<=j<54 and j not in used and "a"<=x[4*j+b]<="z" and x[4*j+b]!=y[0]]
    assert candidates and x[4*a+b:4*a+b+len(y)]==y
    return x,y,a,candidates[0]


def recover_lambada(path,ids,train):
    import string
    assert hashlib.sha256(path.read_bytes()).hexdigest()==PIN
    raw=path.read_text().splitlines(); out=[]
    for i in ids:
        s=json.loads(raw[i])["text"].rstrip(string.whitespace+string.punctuation+"’”»…")
        m=re.search(r"(?<![A-Za-z'’\-])([A-Za-z]{2,12})$",s)
        x=normal(s[:m.start()],VOCAB)[-256:]; y=m[1].lower()
        assert len(x)==256 and x+y not in train
        prev=[q for q in re.finditer(r"(?<![a-z])"+y+r"(?![a-z])",x)
              if q.end()<=216 and not x[q.end()].isalpha()]
        assert prev and prev[-1].start()>=16
        out.append(make_row(x,y,prev))
    return out


def view(s,d,m):
    # Derive by hand from the native state, bypassing the add-on's feature accessor.
    h=torch.cat((d.token_hidden[:,0],m.embed(torch.cat((s.previous,s.pending),1)[:,-4:]).flatten(1)),1)
    k=s.kv.k.permute(0,2,1,3).reshape(len(h),s.commits,-1)
    v=s.kv.v.permute(0,2,1,3).reshape(len(h),s.commits,-1)
    return h,k,v,d.logits[:,0]


def manual(head,f,src,foil):
    h,k,v,b=f
    q=head.query(h); keys=head.key(torch.cat((k,v),-1))
    q=q/torch.linalg.vector_norm(q,dim=-1,keepdim=True).clamp_min(1e-12)
    keys=keys/torch.linalg.vector_norm(keys,dim=-1,keepdim=True).clamp_min(1e-12)
    score=8*(keys*q[:,None]).sum(-1)
    order=score.argsort(dim=1,descending=True,stable=True)
    sc,ix=score.topk(k=2,dim=1)
    distinct=score.gather(1,order[:,:2]).diff(1).flatten()!=0
    boundary=(score.gather(1,order[:,1:3]).diff(1).flatten()!=0) if score.size(1)>2 else torch.ones_like(distinct)
    unique=distinct&boundary
    assert torch.equal(ix[unique],order[unique,:2])
    ww=(sc-sc[:,0:1]).exp(); ww=ww/ww.sum(1,keepdim=True)
    batch=torch.arange(len(h))
    projected=head.value(v[batch[:,None],ix])
    u=(projected*ww[:,:,None]).sum(1)
    live=b+head.out(torch.cat((h,u),1))
    gate=head.gate(torch.cat((h,score.max(1).values[:,None]),1)).flatten()>=0
    result={"off":b,"always_top2":live,"live":torch.where(gate[:,None],live,b)}
    if src is not None:
        for name,jj in (("source",src),("foil",foil)):
            val=head.value(v[batch,jj])
            result[name]=b+head.out(torch.cat((h,val),1))
    return result,ix,gate,ww


@torch.no_grad()
def handshake(m,base,allrows):
    # Check the boundary below/at the 4-commit reader startup, and all four write phases.
    x=encode([r[0][:20] for r in allrows[:4]])
    rows=[]; off_count=0
    for n in (12,13,14,15,16,17,18,19,20):
        s=m.prefill(x[:,:n]); t=base.prefill(x[:,:n])
        d=m.predict(s); z=base.predict(t)
        assert d.source is s and z.source is t
        for attr in ("top","fine","previous","pending"):
            assert torch.equal(getattr(s,attr),getattr(t,attr))
        assert s.commits==t.commits==n//4
        assert torch.equal(s.kv.k,t.kv.k) and torch.equal(s.kv.v,t.kv.v)
        assert torch.equal(d.token_hidden,z.token_hidden) and torch.equal(d.bottleneck,z.bottleneck)
        if s.commits<4:
            assert torch.equal(d.logits,z.logits); off_count+=1
        else:
            h,k,v,b=view(t,z,base);f=(h,k[:,:-2],v[:,:-2],b)
            # Sender/receiver handshake must preserve the same slots, token features, and base logits.
            headf=m.features(s,replace(d,logits=z.logits))
            rr=(torch.cat((headf[0],m.embed(torch.cat((s.previous,s.pending),1)[:,-4:]).flatten(1)),1),*headf[1:])
            assert all(torch.equal(a,b) for a,b in zip(f,rr))
            assert torch.allclose(d.logits[:,0],manual(m.extra,f,None,None)[0]["live"],atol=1e-5,rtol=0)
        tok=x[:,-1:]
        ss=m.accept(s,d,tok); tt=base.accept(t,z,tok)
        assert torch.equal(ss.kv.k,tt.kv.k) and torch.equal(ss.kv.v,tt.kv.v)
        rows.append([n,s.commits,ss.commits])
    return dict(boundaries=rows,bootstrap_off=off_count)


@torch.no_grad()
def bench(base,models,sets,saved):
    report={w:{} for w in models}
    for name,rows in sets.items():
        for w in models:
            report[w][name]=dict(loss_diff_max=0.,live_logit_diff_max=0.,base_off_identical=0,
                route_hits=0,active=0,active_changed=0,selected_value_effect=0,
                unselected_value_inert=0,eligible_source=0,
                min_second_weight=1.,second_under_1pct=0.,expanded_loss=[],normal_loss=[])
        for i in range(0,len(rows),32):
            part=rows[i:i+32]; x=encode([r[0] for r in part]); y=encode([r[1][0] for r in part]).flatten()
            s=base.prefill(x); d=base.predict(s)
            h,k,v,b=view(s,d,base); f=h,k[:,:-2],v[:,:-2],b
            n=len(part); ixr=torch.arange(n)
            src,foil=(torch.tensor([r[j] for r in part]) if part[0][2]>=0 else None for j in (2,3))
            for w,m in models.items():
                a=report[w][name]; head=m.extra
                res,j,gate,weight=manual(head,f,src,foil)
                mirrored=m.predict(s)
                assert mirrored.source is s and torch.equal(mirrored.token_hidden,d.token_hidden)
                live_delta=float((mirrored.logits[:,0]-res["live"]).abs().max())
                assert live_delta<=1e-5
                a["live_logit_diff_max"]=max(a["live_logit_diff_max"],live_delta)
                assert torch.equal(res["live"][~gate],b[~gate])
                a["base_off_identical"]+=int((~gate).sum());a["active"]+=int(gate.sum())
                a["active_changed"]+=int(((mirrored.logits[:,0]!=b).any(1)&gate).sum())
                a["min_second_weight"]=min(a["min_second_weight"],float(weight[:,1].min()))
                a["second_under_1pct"]+=int((weight[:,1]<.01).sum())
                if src is not None:
                    a["eligible_source"]+=int((src<f[1].size(1)).sum())
                    a["route_hits"]+=int((j==src[:,None]).any(1).sum())
                # Perturb a selected value with fixed scores; do not conflate scoring on V with readout.
                sc,_=head.route(f); before,_=head.read(f,sc)
                altered=f[2].clone(); altered[ixr,j[:,1],0]+=20.
                changed,_=head.read((h,f[1],altered,b),sc)
                a["selected_value_effect"]+=int(((before-changed).abs().amax(1)>1e-5).sum())
                untouched=(j[:,0]+1)%f[2].shape[1]
                untouched=torch.where(untouched==j[:,1],(untouched+1)%f[2].shape[1],untouched)
                assert not (untouched[:,None]==j).any()
                alt=f[2].clone(); alt[ixr,untouched,0]+=20.
                zz,_=head.read((h,f[1],alt,b),sc)
                assert torch.equal(zz,before)
                a["unselected_value_inert"]+=n
                for key,z in res.items():
                    loss=(-torch.log_softmax(z,dim=1)[ixr,y]).tolist()
                    ref=saved[w][name][key][i:i+n]
                    diff=max(abs(a-b) for a,b in zip(loss,ref,strict=True))
                    assert diff<=1e-5,(w,name,key,diff)
                    a["loss_diff_max"]=max(a["loss_diff_max"],diff)
                # Explicit limit bypass diagnostic: score the two excluded recent slots.
                # It is not a retrained or promoted configuration.
                extra=manual(head,(h,k,v,b),src,foil)[0]["live"]
                a["expanded_loss"].extend((-extra.log_softmax(1)[ixr,y]).tolist())
                a["normal_loss"].extend((-res["live"].log_softmax(1)[ixr,y]).tolist())
        for w in models:
            a=report[w][name]
            a["including_last_two_minus_normal_nll"]=mean(a.pop("expanded_loss"))-mean(a.pop("normal_loss"))
            a["rows"]=len(rows)
    return report


def main(a):
    torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    root=Path(__file__).resolve().parents[1]
    arch=root/"results/top2-width"
    chart=json.loads((arch/"summary.json").read_text())
    raw=json.loads((arch/"seed-1501-per-row.json").read_text())
    tr,ate=alice(a.alice);_,ote=oz(a.oz)
    sets={}
    for book,txt in (("alice",ate),("oz",ote)):
        for label,success in ((book,True),(book+"_no_repeat",False)):
            sets[label]=recover_book(txt,chart["sets"][label]["ids"],success,tr)
    sets["lambada"]=recover_lambada(a.lambada,chart["sets"]["lambada"]["ids"],tr)
    models={w:load_export(root/f"checkpoints/natural-top2-width/natural-top2-{w}-1501.pt") for w in ("16","64")}
    baseline=Wide(2).eval().requires_grad_(False)
    b={k:v for k,v in models["16"].state_dict().items() if not k.startswith("extra.")}
    c={k:v for k,v in models["64"].state_dict().items() if not k.startswith("extra.")}
    assert b.keys()==c.keys() and all(torch.equal(t,c[k]) for k,t in b.items())
    baseline.load_state_dict(b,strict=True)
    checks={w:handshake(m,baseline,sets["alice"]) for w,m in models.items()}
    stats=bench(baseline,models,sets,raw)
    print(json.dumps(dict(base_tensors=len(b),base_weights_identical=True,handshake=checks,datasets=stats),indent=2))


if __name__=="__main__":
    a=argparse.ArgumentParser()
    for label in ("alice","oz","lambada"): a.add_argument(label,type=Path)
    main(a.parse_args())
