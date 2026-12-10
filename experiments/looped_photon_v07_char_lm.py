"""Character-LM training on Gutenberg ebook #11 with chapter holdout."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import unicodedata

import torch
from torch.nn import functional as F
from looped_photon_v07_model import LoopedPhotonLM


SOURCE="https://www.gutenberg.org/cache/epub/11/pg11.txt"
DIGEST="01b38ea4c710a84bc18d0bd41271a5a1a92b94e97b2812f4dece97d4a694725e"
VOCAB="abcdefghijklmnopqrstuvwxyz \n.,!?;:'-\"0123456789"


def corpus(path):
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=DIGEST:
        raise ValueError("unexpected Gutenberg edition digest")
    text=raw.decode("utf-8-sig").replace("\r\n","\n")
    marks=list(re.finditer(r"^CHAPTER (I|II|III|IV|V|VI|VII|VIII|IX|X|XI|XII)\.\s*$",text,re.M))
    assert [m[1] for m in marks]==["I","II","III","IV","V","VI","VII","VIII","IX","X","XI","XII"]
    end=text.index("*** END OF",marks[-1].end())
    def normalize(t):
        t=unicodedata.normalize("NFKC",t).lower().translate(str.maketrans({"’":"'","‘":"'","“":'"',"”":'"',"—":"-","–":"-","…":"..."}))
        t="".join(x if x in VOCAB else " " for x in t)
        return re.sub(r" +"," ",t).strip()
    # Fixed chapter split, selected without looking at validation losses.
    return normalize(text[marks[0].end():marks[10].start()]),normalize(text[marks[-1].end():end])


def windows(text,n,width,seed,exclude=None):
    g=torch.Generator().manual_seed(seed)
    start=torch.randperm(len(text)-width+1,generator=g).tolist()
    picks=[]
    for i in start:
        s=text[i:i+width]
        if exclude is None or s not in exclude:
            picks.append(s)
        if len(picks)==n:
            break
    assert len(picks)==n
    return picks


def encode(rows):
    index={c:i for i,c in enumerate(VOCAB)}
    return torch.tensor([[index[c] for c in row] for row in rows],dtype=torch.long)


def baseline(data,test,context):
    v=len(VOCAB)
    mono=torch.bincount(data,minlength=v).double()+.5
    mono/=mono.sum()
    key=data[:-1]*v+data[1:]
    bi=torch.bincount(key,minlength=v*v).double().reshape(v,v)+.5
    bi/=bi.sum(-1,keepdim=True)
    k=(data[:-2]*v+data[1:-1])*v+data[2:]
    tri=torch.bincount(k,minlength=v**3).double().reshape(v,v,v)+.5
    tri/=tri.sum(-1,keepdim=True)
    t=test[:,context:]
    pts={"unigram":mono.expand(*t.shape,v),"bigram":bi[test[:,context-1:-1]],
         "trigram":tri[test[:,context-2:-2],test[:,context-1:-1]]}
    return {name:dict(ce=float(-val.gather(-1,t.unsqueeze(-1)).log().mean()),
                      acc=float((val.argmax(-1)==t).float().mean())) for name,val in pts.items()}


@torch.no_grad()
def eval_model(model,test,context):
    model.eval()
    ce_sum=correct=total=0
    for batch in test.split(16):
        logits,_=model.score(batch[:,:context],batch[:,context:])
        y=batch[:,context:]
        ce_sum+=float(F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction="sum"))
        correct+=int((logits.argmax(-1)==y).sum())
        total+=y.numel()
    return dict(ce=ce_sum/total,acc=correct/total,count=total)


@torch.no_grad()
def samples(model,rows,context):
    model.eval()
    p=encode([r[:context] for r in rows[:4]])
    state=model.prefill(p)
    pick=[]
    g=torch.Generator().manual_seed(583811)
    for _ in range(48):
        decision=model.predict(state)
        value,index=decision.logits[:,0].topk(6,dim=-1)
        draw=torch.multinomial((value/.85).softmax(-1),1,generator=g)
        token=index.gather(-1,draw)
        state=model.accept(state,decision,token)
        pick.append(token)
    return [dict(prompt=r[:context],sample="".join(VOCAB[i] for i in t)) for r,t in zip(rows,torch.cat(pick,1).tolist())]


def run(path,steps,weights):
    torch.manual_seed(7407)
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    text,heldout=corpus(path)
    context,new=13,8
    rows=windows(heldout,256,context+new,551,exclude=text)
    t=encode(rows)
    train=encode([text])[0]
    m=LoopedPhotonLM(vocab=len(VOCAB))
    b=baseline(train,t,context)
    before=eval_model(m,t,context)
    opt=torch.optim.AdamW(m.parameters(),lr=.0025)
    g=torch.Generator().manual_seed(59031)
    m.train()
    traj=[]
    for i in range(steps):
        starting=torch.randint(len(train)-context-new+1,(12,),generator=g)
        seq=train[starting[:,None]+torch.arange(context+new)[None,:]]
        y=seq[:,context:]
        logits,_=m.score(seq[:,:context],y)
        loss=F.cross_entropy(logits.flatten(0,1),y.flatten())
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nnorm=torch.nn.utils.clip_grad_norm_(m.parameters(),2.0,error_if_nonfinite=True)
        opt.step()
        if (i+1)%50==0:
            row=[i+1,float(loss.detach()),float(nnorm)]
            traj.append(row)
            print(row,file=sys.stderr,flush=True)
    after=eval_model(m,t,context)
    out=samples(m,rows,context)
    if weights is not None:
        torch.save({"state_dict":m.state_dict(),"config":{"vocab":len(VOCAB),"depth":2,"rho":.5},
                    "alphabet":VOCAB,"source":SOURCE,"source_sha256":DIGEST},weights)
        d=torch.load(weights,map_location="cpu",weights_only=True)
        restore=LoopedPhotonLM(**d["config"])
        restore.load_state_dict(d["state_dict"],strict=True)
        assert after==eval_model(restore,t,context)
        assert out==samples(restore,rows,context)
    print(json.dumps(dict(source=SOURCE,source_sha256=DIGEST,params=sum(p.numel() for p in m.parameters()),
                          alphabet=VOCAB,train_characters=len(text),heldout_characters=len(heldout),
                          train_chapters="I–X",excluded_chapter="XI",test_chapter="XII",steps=steps,
                          train_target_positions=steps*12*new,heldout_windows=len(rows),context=context,
                          before=before,after=after,baselines=b,train_trace=traj,samples=out,
                          checkpoint_exact_replay=weights is not None),ensure_ascii=False,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("text",type=Path)
    p.add_argument("--steps",type=int,default=400)
    p.add_argument("--checkpoint",type=Path)
    a=p.parse_args()
    run(a.text,a.steps,a.checkpoint)
