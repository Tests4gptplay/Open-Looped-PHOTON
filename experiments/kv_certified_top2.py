"""Learned query-to-slot agreement, then the same weighted Top-2 read."""
import argparse
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

import kv_targeted_top2 as p


class CertifiedTop2(p.TargetedTop2):
    def __init__(self,hidden,width,observation):
        super().__init__(hidden,width,observation)
        self.intent=nn.Sequential(nn.Linear(hidden+observation,48),nn.GELU(),nn.Linear(48,5))
        self.identity=nn.Sequential(nn.LayerNorm(2*width),nn.Linear(2*width,64),nn.GELU(),nn.Linear(64,5))

    def components(self,h,k,v,b,obs):
        score,_=super().scores(h,k,v,b,obs)
        return score,self.intent(torch.cat((h,obs),-1)),self.identity(torch.cat((k,v),-1))

    def matches(self,query,tag):
        q=query.argmax(-1)
        return (q[:,None]!=0)&(tag.argmax(-1)==q[:,None])

    def scores(self,*f):
        score,q,k=self.components(*f)
        return score,2*self.matches(q,k).any(1).to(score.dtype)-1

    def forward(self,f):
        h,k,v,b,obs=f
        score,q,tag=self.components(*f)
        allowed=self.matches(q,tag)
        valid=allowed.any(1)
        masked=score.masked_fill(~allowed,-torch.inf)
        weights,ids=masked.topk(2,1)
        # Use an explicit invalid index for reporting, not a padding slot counted as a hit.
        ids_out=ids.masked_fill(~weights.isfinite(),-1)
        if not bool(valid.any()):
            return b,ids_out,2*valid.to(score.dtype)-1
        w=weights[valid]
        offsets=ids[valid]
        vv=v[valid].gather(1,offsets[:,:,None].expand(-1,-1,v.size(-1)))
        actual=w.isfinite()
        values=vv.new_zeros((*vv.shape[:2],16))
        values[actual]=self.v(vv[actual])
        pooled=(w.softmax(1)[:,:,None]*values).sum(1)
        out=b.clone()
        out[valid]=self.logit(h[valid],pooled,b[valid])
        return out,ids_out,2*valid.to(score.dtype)-1


def key_class(t):
    matches=t.unsqueeze(-1)==p.KEYS
    seq=torch.arange(1,5)
    return (matches*seq).sum(-1)


def annotations(x,phase):
    groups=x.reshape(len(x),32,4)[:,:30]
    index=2 if phase==0 else 1
    tags=key_class(groups[:,:,index])
    q=key_class(x[:,126])
    # Only marked record groups in the constructors contain key digits.
    assert torch.all((tags>0).sum(1)==2)
    assert torch.all((tags==q[:,None]).sum(1)==1)
    mask=~(tags[:,:,None]==torch.arange(1,5)).any(1)
    priority=(torch.arange(4)[None,:]+torch.arange(len(x))[:,None])%4
    absent=priority.masked_fill(~mask,-1).argmax(1)+1
    return tags,q,absent


def train(net,fit,hard,post,plain,seed,steps):
    x,t,y,tags,query=fit
    miss,keys=hard
    rng=torch.Generator().manual_seed(seed+87171)
    opt=torch.optim.AdamW(net.parameters(),lr=.0025)
    trace=[]
    weights=torch.tensor([1.,6.,6.,6.,6.])
    for j in range(sum(steps)):
        i=torch.randint(len(y),(64,),generator=rng)
        f=p.idx(x,i)
        h,k,v,b,obs=f
        sc,qi,ki=net.components(*f)
        rr=torch.arange(len(i))
        rk=t[i]
        ans=p.VAL[y[i]]
        loss_read=F.cross_entropy(net.logit(h,net.v(v[rr,rk]),b),ans)
        if j>=steps[0]:
            z,_,gate=net(f)
            # Wrong selections with a nonzero gate remain in this loss.
            ok=gate>0
            if ok.any():
                loss_read=.5*loss_read+F.cross_entropy(z[ok],ans[ok])
        route=F.cross_entropy(sc,rk)
        tags_loss=F.cross_entropy(ki.flatten(0,1),tags[i].flatten(),weight=weights)
        qloss=F.cross_entropy(qi,query[i])
        hh=torch.randint(len(keys),(32,),generator=rng)
        _,mq,_=net.components(*p.idx(miss,hh))
        qloss=qloss+F.cross_entropy(mq,keys[hh])
        no=p.cat([p.idx(d,torch.randint(len(d[0]),(16,),generator=rng)) for d in (post,plain)])
        _,qq,kk=net.components(*no)
        qloss=qloss+F.cross_entropy(qq,torch.zeros(len(qq),dtype=torch.long))
        # Plain prose is supervised as background for this particular record grammar.
        tags_loss=tags_loss+.5*F.cross_entropy(kk[16:].flatten(0,1),torch.zeros(kk[16:].numel()//5,dtype=torch.long))
        loss=loss_read+route+tags_loss+qloss
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),4.,error_if_nonfinite=True)
        opt.step()
        if j+1 in steps or j+1==sum(steps) or (j+1)%100==0:
            trace.append(dict(step=j+1,loss=float(loss.detach())))
    return trace


def main(a):
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    ck=torch.load(a.base,map_location="cpu",weights_only=True)
    oldck=torch.load(a.prior,map_location="cpu",weights_only=True)
    digest=p.weight_sha(a.base)
    assert ck["arm"]=="B" and ck["alphabet"]==p.base.VOCAB and oldck["base_sha256"]==digest
    m=p.TargetedBridge(**ck["config"]).eval()
    native=p.TargetedBridge(policy="native",**ck["config"]).eval()
    for one in (m,native):
        one.load_state_dict(ck["state_dict"],strict=True);one.requires_grad_(False)
    tr,te=(p.base.alice if a.book=="alice" else p.base.oz)(a.text)
    train_rows=p.corpus_rows(tr,16 if a.smoke else 256,128,80318)
    test_rows=p.corpus_rows(te,8 if a.smoke else 128,128,91461,exclude=tr)
    plain_tr=p.base.encode(p.base.windows(tr,16 if a.smoke else 256,129,622151))
    plain_te=p.base.encode(p.base.windows(te,8 if a.smoke else 256,129,922171,exclude=tr))
    otr,_,_=p.collect(m,plain_tr[:,:128])
    ote,_,_=p.collect(m,plain_te[:,:128])
    splits={}
    for phase,position in p.PHASES.items():
        print(a.book,phase,"capture",file=sys.stderr,flush=True)
        x,_,t,y=p.examples(train_rows,position,180781,False)
        ft,neg,ps=p.collect(m,x,t,y,position,True)
        tag,q,miss=annotations(x,position)
        xx,_,tt,yy=p.examples(test_rows,position,290147,True)
        z,ng,pt=p.collect(m,xx,tt,yy,position,True)
        te_tag,te_q,te_miss=annotations(xx,position)
        prior,_,_=p.collect(native,xx[:len(test_rows)])
        n=len(test_rows)
        raw=xx[:n].reshape(n,32,4)
        alt=xx[2*n:].reshape(n,32,4)
        dec=(raw!=alt).any(2)
        assert torch.all(dec.sum(1)==1)
        splits[phase]=dict(ft=ft,t=t,y=y,tag=tag,q=q,miss=miss,neg=neg,ps=ps,z=z,tt=tt,yy=yy,
                           te_tag=te_tag,te_q=te_q,te_miss=te_miss,ng=dict(features=ng,decoy=dec.long().argmax(1)),pt=pt,prior=prior,x=xx)
    merge=lambda k:torch.cat([z[k] for z in splits.values()])
    fit_data=(p.cat([z["ft"] for z in splits.values()]),*[merge(k) for k in ("t","y","tag","q")])
    h,k,v,b,obs=fit_data[0]
    old=p.base.Readout(h.size(1),k.size(2)).eval();old.load_state_dict(oldck["reader"],strict=True)
    runs=[]
    for seed in p.base.SEEDS[:1] if a.smoke else p.base.SEEDS:
        torch.manual_seed(seed)
        head=CertifiedTop2(h.size(1),k.size(2),obs.size(1)).eval()
        inc=head.load_state_dict(old.state_dict(),strict=False)
        assert not inc.unexpected_keys
        trace=train(head,fit_data,(p.cat([z["neg"] for z in splits.values()]),merge("miss")),
                    p.cat([z["ps"] for z in splits.values()]),otr,seed,(2,2) if a.smoke else (200,250))
        scores={}
        for ph,z in splits.items():
            row=p.tests(head,old,z["z"],z["prior"],z["tt"],z["yy"],z["ng"],z["pt"])
            with torch.no_grad():
                _,q,kx=head.components(*z["z"])
                _,mq,_=head.components(*z["ng"]["features"])
                row.update(tag_accuracy=float((kx.argmax(-1)==z["te_tag"]).float().mean()),
                           query_accuracy=float((q.argmax(-1)==z["te_q"]).float().mean()),
                           missing_query_accuracy=float((mq.argmax(-1)==z["te_miss"]).float().mean()))
            scores[ph]=row
        txt=p.ordinary(head,ote,plain_te[:,128])
        ckrt=p.contract(m,head,splits["last"]["x"][:4])
        print(a.book,seed,scores,txt,file=sys.stderr,flush=True)
        runs.append(dict(seed=seed,trace=trace,phase=scores,ordinary=txt,contract=ckrt))
        if a.save and not a.smoke and seed==p.base.SEEDS[0]:
            torch.save(dict(base_sha256=digest,mode="certified-top2-v2",seed=seed,observation=obs.size(1),
                    width=k.size(2),hidden=h.size(1),state_dict=head.state_dict()),a.save)
    print(json.dumps(dict(book=a.book,base_sha256=digest,prior_sha256=p.weight_sha(a.prior),
                  torch_version=torch.__version__,smoke=a.smoke,runs=runs),indent=2,allow_nan=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("book",choices=("alice","oz"))
    parser.add_argument("text",type=Path)
    parser.add_argument("base",type=Path)
    parser.add_argument("prior",type=Path)
    parser.add_argument("--save",type=Path)
    parser.add_argument("--smoke",action="store_true")
    main(parser.parse_args())
