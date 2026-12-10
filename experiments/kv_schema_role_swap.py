"""Test retrieval when identical record/query tokens carry two different schemas."""
import argparse
import itertools
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

from kv_answer_pairs import load_base
from kv_multikey import SEEDS
from open_looped_photon_kv_repair import VOCAB

ALPH = torch.tensor([VOCAB.index(c) for c in "abcdefghi"])
MARK = torch.tensor([VOCAB.index(c) for c in "jkl"])
QMARK = VOCAB.index("?")
PAIRS = torch.tensor([(a,b) for a,b in itertools.permutations(range(9),2)])
TRAIN = torch.tensor([[2,0,1],[0,2,1]])
TEST = torch.tensor([[0,1,2]])


def make(n, seed, held=False):
    g=torch.Generator().manual_seed(seed)
    configs=TEST if held else TRAIN
    order=configs[torch.randint(len(configs),(n,),generator=g)]
    reverse=torch.tensor([1,0,2])[order]
    a,b=PAIRS[torch.randint(len(PAIRS),(n,),generator=g)].T
    direct=torch.stack((a,b),1)
    flipped=direct.flip(1)
    pr=PAIRS[None].expand(n,-1,-1)
    forbidden=(pr==direct[:,None]).all(-1)|(pr==flipped[:,None]).all(-1)
    distract=torch.rand(n,len(PAIRS),generator=g).masked_fill(forbidden,2).argsort(-1)[:,:14]
    key=torch.cat((direct[:,None],flipped[:,None],PAIRS[distract]),1)
    vals=torch.randint(9,(n,16),generator=g)
    vals[:,1]=(vals[:,0]+torch.randint(1,9,(n,),generator=g))%9
    place=torch.rand(n,16,generator=g).argsort(-1)
    records=torch.cat((key,vals[:,:,None]),2).gather(1,place[:,:,None].expand(-1,-1,3))
    x=ALPH[records.gather(2,order[:,None].expand_as(records))]
    h=torch.stack((order,reverse),1).flatten(0,1)
    q=ALPH[direct].repeat_interleave(2,0)
    gold=place.argsort(1)[:,:2].flatten()
    truth=ALPH[vals[:,:2].flatten()]
    x=x.repeat_interleave(2,0)
    assert torch.all(gold[::2]!=gold[1::2]) and torch.all(truth[::2]!=truth[1::2])
    assert torch.equal(x[::2],x[1::2]) and torch.equal(q[::2],q[1::2])
    canon=x.gather(2,h.argsort(1)[:,None].expand_as(x))
    hit=(canon[:,:,:2]==q[:,None]).all(-1)
    assert torch.all(hit.sum(-1)==1) and torch.equal(hit.long().argmax(1),gold)
    assert torch.equal(canon[torch.arange(len(gold)),gold,2],truth)
    return x,q,MARK[h],h,gold,truth


class Reader(nn.Module):
    def __init__(self, emb):
        super().__init__()
        self.emb=nn.Embedding.from_pretrained(emb,freeze=True)
        self.parser=nn.Linear(emb.size(1),3)
        self.token=nn.Sequential(nn.Linear(emb.size(1),32),nn.GELU(),nn.Linear(32,16))
        self.value=nn.Sequential(nn.Linear(16,32),nn.GELU(),nn.Linear(32,16))
        self.answer=nn.Sequential(nn.Linear(16,64),nn.GELU(),nn.Linear(64,len(VOCAB)))

    def features(self,x,q,h,oracle=None):
        fields=self.token(self.emb(x))
        query=self.token(self.emb(q))
        p=self.parser(self.emb(h)) if h is not None else fields.new_zeros((len(x),3,3))
        # Map physical slots to semantic fields; each field is read as a weighted sum.
        w=(p*4).softmax(dim=1) if oracle is None else F.one_hot(oracle,3).to(fields.dtype)
        semantic=torch.einsum("bpr,bspd->bsrd",w,fields)
        return semantic,query,self.value(semantic[:,:,2]),p

    def forward(self,x,q,h,mask=None,oracle=None):
        z,u,v,p=self.features(x,q,h,oracle)
        # Share role-specific token projection for query/record; never compare across roles.
        s=(F.normalize(z[:,:,:2],dim=-1)*F.normalize(u,dim=-1)[:,None]).sum((-1,-2))*8
        save=s
        if mask is not None:
            s=s.masked_fill(~mask,-torch.inf)
        return self.answer((s.softmax(-1)[:,:,None]*v).sum(1)),save,p


class Index(nn.Module):
    def __init__(self,reader):
        super().__init__()
        self.reader=reader
        self.k=nn.Linear(48,32)
        self.q=nn.Linear(32,32)
        self.g=nn.Linear(32,4)
        self.top=2

    def forward(self,x,q,h,mask=None,oracle=None):
        with torch.no_grad():
            z,u,v,p=self.reader.features(x,q,h,oracle)
        u=u.flatten(1)
        qv=F.normalize(self.q(u).reshape(-1,4,8),dim=-1)
        kv=F.normalize(self.k(z.flatten(2)).unflatten(-1,(4,8)),dim=-1)
        s=((qv[:,None]*kv).sum(-1).relu()*F.softplus(self.g(u))[:,None]).sum(-1)*8
        save=s
        if mask is None and self.top:
            mask=torch.zeros_like(s,dtype=torch.bool).scatter_(1,s.topk(self.top,1).indices,True)
        if mask is not None:
            s=s.masked_fill(~mask,-torch.inf)
        return self.reader.answer((s.softmax(-1)[:,:,None]*v).sum(1)),save,p


@torch.no_grad()
def score(model,d):
    x,q,h,hr,g,y=d
    row=torch.arange(len(y))
    flip=row.reshape(-1,2).flip(1).flatten()
    ans,s,p=model(x,q,h)
    a=ans.argmax(-1)
    wrong=model(x,q,h[flip])[0].argmax(-1)
    null=model(x,q,None)[0].argmax(-1)
    assert torch.equal(null[::2],null[1::2])
    assert torch.equal(wrong,a[flip])
    o=model(x,q,h,oracle=hr)[0].argmax(-1)
    ob=model(x,q,h,mask=F.one_hot(g,16).bool())[0].argmax(-1)
    # Edit one value field only. The alternate differs from the original; its identity is held out.
    value_idx=(hr==2).long().argmax(1)
    assert (ALPH==y[:,None]).any(1).all()
    alt=ALPH[((ALPH==y[:,None]).long().argmax(1)+2+row%7)%9]
    t=x.clone(); t[row,g,value_idx]=alt
    u=x.clone(); u[row,g[flip],value_idx]=alt
    target=model(t,q,h)[0].argmax(-1)
    other=model(u,q,h)[0].argmax(-1)
    f=lambda v:float(v.float().mean())
    return dict(answer=f(a==y),top1=f(s.argmax(1)==g),top2=f((s.topk(2,1).indices==g[:,None]).any(1)),
                both_schemas=f((a==y).reshape(-1,2).all(1)),wrong_header=f(wrong==y),
                wrong_header_opposite=f(wrong==y[flip]),no_header=f(null==y),
                no_header_both=f((null==y).reshape(-1,2).all(1)),
                oracle_parser=f(o==y),oracle_block=f(ob==y),parser=f(p.argmax(-1)==hr),
                target_pair=f((a==y)&(target==alt)),unrelated_unchanged=f(a==other))


def fit(model, teacher, arm, data, val, seed, smoke):
    steps,warm=(500,200) if arm=="teacher" else (800,300)
    if smoke:
        steps,warm=2,1
    rng=torch.Generator().manual_seed(seed+6922)
    opt=torch.optim.AdamW(filter(lambda p:p.requires_grad, model.parameters()),lr=.0025)
    trace=[]
    for j in range(steps):
        ix=torch.randint(len(data[0]),(192,),generator=rng)
        x,q,h,hr,g,y=(v[ix] for v in data)
        if arm=="teacher":
            mask=F.one_hot(g,16).bool() if j<warm else None
            a,s,p=model(x,q,h,mask)
            aux=.5*F.cross_entropy(p.flatten(0,1),hr.flatten())+(.5*F.cross_entropy(s,g) if mask is None else 0)
        else:
            model.top=None if j<warm else 2
            a,s,p=model(x,q,h)
            if arm=="distilled":
                with torch.no_grad():
                    t=teacher(x,q,h)[1]
                aux=F.kl_div(s.log_softmax(-1),t.softmax(-1),reduction="batchmean")
            else:
                aux=s.new_zeros(())
        ce=F.cross_entropy(a,y)
        loss=ce+aux
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if j+1 in (warm,steps) or (j+1)%100==0:
            trace.append(dict(step=j+1,ce=float(ce.detach()),aux=float(aux.detach()),validation=score(model,val)))
    return trace


def main(a):
    torch.set_num_threads(1)
    base,digest=load_base(a.base)
    emb=base.embed.weight.detach()
    val,test=make(192,63939),make(256,63113,held=True)
    if a.load:
        state=torch.load(a.load,weights_only=True)
        assert state["base_sha256"]==digest
        m=Index(Reader(emb)).eval();m.load_state_dict(state["state"],strict=True)
        print(json.dumps(score(m,test),indent=2))
        return
    data=make(1280,62831)
    rows=[]
    for seed in SEEDS[:1] if a.smoke else SEEDS:
        torch.manual_seed(seed)
        t=Reader(emb).eval()
        tr=fit(t,t,"teacher",data,val,seed,a.smoke)
        gv=score(t,val)
        passed=gv["answer"]>=.95 and gv["oracle_block"]>=.95 and gv["both_schemas"]>=.90 and gv["parser"]>=.95
        rows.append(dict(seed=seed,arm="teacher",trace=tr,gate=gv,passed=passed,test=score(t,test)))
        print(seed,"teacher",passed,rows[-1]["test"],file=sys.stderr,flush=True)
        if not passed and not a.smoke:
            continue
        t.requires_grad_(False)
        for arm in ("answer_only","distilled"):
            torch.manual_seed(seed+9327)
            m=Index(t).eval()
            tr=fit(m,t,arm,data,val,seed,a.smoke)
            rows.append(dict(seed=seed,arm=arm,trace=tr,test=score(m,test)))
            print(seed,arm,rows[-1]["test"],file=sys.stderr,flush=True)
            if a.save and not a.smoke and arm=="distilled" and seed==SEEDS[0]:
                torch.save(dict(base_sha256=digest,seed=seed,state=m.state_dict()),a.save)
    print(json.dumps(dict(base_sha256=digest,torch_version=torch.__version__,runs=rows,
                          smoke=a.smoke,test_queries=len(test[0])),indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("--save",type=Path)
    p.add_argument("--load",type=Path)
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())
