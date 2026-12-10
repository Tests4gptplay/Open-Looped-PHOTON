"""Explicit natural questions over frozen C K/V; no raw-history field parser."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import time

import torch
from torch import nn
from torch.nn import functional as F

from kv_anchor_suffix_tune import novel
from kv_bc_fixed_loop_continuation import greedy
from kv_bc_matched_reader import VOCAB, backbone, encode, features, read, state_sha, windows

C_SEED=8441
SEEDS=(9621,9643,9677)
BOOKS={98:'d54c2b80d40a40b982cd88852c6180bb944d95acdb028af3d0e01a1750681784',
       74:'74d77384b123a6360db9ab58463cff8b38df8525fbdc6000c81ee388e1f3cf10'}
WIDTH=96
QWIDTH=32
NSTEPS=1350
NTRAIN=1536
NHELD=128
DOT=VOCAB.index('.')
SPACE=VOCAB.index(' ')
ROLES=('guard','clerk','nurse','cook','pilot','judge','smith','baker','sailor','rider','porter','guide')
TRAIN=tuple('adam alan aldo alex andy anya arlo axel bart beau bert beth bill brad cari cleo cory dana dave dawn drew duke edna elsa emil eric evan ezra finn fred gail gary gina glen gwen hank hugh ivan jade jake jean jill joel joey john jude judy juno karl kate kira lana leah lena levi lola luis luke mark maya mike mila mork nora noel odin olga omar otis paul pete rita rory rose ruby ruth saul sean seth sven tara tess tony vera vlad walt wren zack zara'.split())
HELD=tuple('anna alys amir anil arti aviv boaz bria bryn cinq cole cyra dion dora edie elin enzo gale hiro hugo iris isla jody jory kian knut lana lino luca mack mara mika milo mina neve nico nola oren oska reid rhea roby roxy sofi syed tyra umaa vega will yuri zeno zoya'.split())
HELD=tuple(x for x in HELD if x not in TRAIN)
assert all(len(w)==4 and w.isalpha() for w in TRAIN+HELD)
assert len(set(TRAIN+HELD))==len(TRAIN)+len(HELD)


def read_book(data,i):
    return read(data,i) if i not in BOOKS else novel(data/f'{i}.txt',BOOKS[i])


def make_rows(book,n,w,seed,blocked):
    r=random.Random(seed)
    seen=set(); banned=set(TRAIN+HELD+ROLES)
    ans=[]
    for _ in range(n*200):
        i=r.randrange(len(book)-w)
        s=book[i:i+w]
        if s in seen or any(s in src for src in blocked) or banned.intersection(re.findall('[a-z]+',s)):
            continue
        seen.add(s);ans.append(s)
        if len(ans)==n:return ans
    raise ValueError('not enough disjoint filler excerpts')


def phrase(role,name,var):
    f=('the {role} is named ', 'they call the {role} ', 'the {role} goes by ')[var]
    p=' '+f.format(role=role)
    return p+name+'. ',len(p)


def question(role,var):
    f=('what is the {role} called?', "what is the {role}'s name?", 'who serves as the {role}?')[var]
    return f.format(role=role).ljust(QWIDTH)


def family(rows,seed,held=False,paraphrase=False):
    r=random.Random(seed)
    pool=HELD if held else TRAIN
    panels=[[] for _ in range(6)]
    routes=[]; val=[]; nears=[]
    for n,raw in enumerate(rows):
        assert len(raw)==WIDTH
        role=r.sample(ROLES,3)
        a,b,c,d=r.sample(pool,4)
        near=(bool(n%2) if held else bool(r.getrandbits(1)))
        p=r.randrange(4,16)
        q=r.randrange(47,57)
        s,t=(q,p) if near else (p,q)
        one,off=phrase(role[0],a,2 if paraphrase else r.randrange(2))
        two,off2=phrase(role[1],b,2 if paraphrase else r.randrange(2))
        cut=s+off;cut2=t+off2
        poslist=sorted([(s,one),(t,two)])
        assert poslist[0][0]+len(poslist[0][1])<=poslist[1][0]
        frame=raw
        for j,phrase_text in poslist:
            frame=frame[:j]+phrase_text+frame[j+len(phrase_text):]
        var=2 if paraphrase else r.randrange(2)
        qa, qb, qm=(question(w,var) for w in role)
        counter=frame[:cut]+c+frame[cut+4:]
        decoy=frame[:cut2]+d+frame[cut2+4:]
        blank=(' the lamps were off. ' if len(one)>=21 else ' it was quiet. ').ljust(len(one))
        assert len(blank)==len(one)
        deleted=frame[:s]+blank+frame[s+len(one):]
        assert counter[-8:]==frame[-8:] and decoy[-8:]==frame[-8:]
        for j,x in enumerate([(frame,qa),(counter,qa),(frame,qb),(decoy,qa),(frame,qm),(deleted,qa)]):
            panels[j].append(x)
        routes.append((cut,cut,cut2,cut,WIDTH,WIDTH))
        val.append((a+'.',c+'.',b+'.',a+'.','.    ','.    '))
        nears.append(near)
    xs=[encode([x[0] for x in p]) for p in panels]
    qs=[encode([x[1] for x in p]) for p in panels]
    yy=[encode(list(a)) for a in zip(*val,strict=True)]
    return xs,qs,yy,torch.tensor(routes).T,nears


class NarrativeReader(nn.Module):
    def __init__(self,d=64,h=48):
        super().__init__()
        self.h=h
        self.inverse=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,96),nn.GELU(),nn.Linear(96,4*h))
        self.recon=nn.Linear(h,len(VOCAB))
        self.q_embedding=nn.Embedding(len(VOCAB),h)
        self.q_rnn=nn.GRU(h,h,batch_first=True)
        self.route_conv=nn.Conv1d(h,h,19,padding=9)
        self.route_norm=nn.LayerNorm(h)
        self.question_norm=nn.LayerNorm(h)
        self.null_rank=nn.Sequential(nn.Linear(2*h,h),nn.GELU(),nn.Linear(h,1))
        self.null=nn.Parameter(torch.zeros(4,h))
        self.initial=nn.Sequential(nn.Linear(4*h,h),nn.Tanh())
        self.next=nn.GRUCell(2*h,h)
        self.value=nn.Linear(h,len(VOCAB))

    def memory(self,cache):
        return self.inverse(cache).reshape(len(cache),-1,self.h)

    def rank(self,mem,q):
        z,_=self.q_rnn(self.q_embedding(q))
        n=torch.arange(len(z))
        last=torch.where(q!=SPACE,torch.arange(q.shape[1])[None,:],0).amax(1)
        query=self.question_norm(z[n,last])
        candidates=self.route_norm(self.route_conv(mem.transpose(1,2)).transpose(1,2))
        rel=(candidates*query[:,None]).sum(2)*self.h**-.5
        null=self.null_rank(torch.cat((query,candidates.mean(1)),1))
        return torch.cat((rel,null),1)

    def take(self,mem,selected):
        w=mem.size(1)
        target=(selected[:,None]+torch.arange(4)[None,:]).clamp_max(w-1)
        payload=mem[torch.arange(len(mem))[:,None],target]
        return torch.where((selected==w)[:,None,None],self.null[None],payload)

    def decode(self,payload,y=None):
        h=self.initial(payload.flatten(1))
        last=h.new_zeros(h.shape)
        outputs=[]
        for j in range(5):
            feat=payload[:,min(j,3)]
            h=self.next(torch.cat((last,feat),1),h)
            z=self.value(h) + (self.recon(feat) if j<4 else 0)
            outputs.append(z)
            last=self.q_embedding(z.argmax(1) if y is None else y[:,j])
        return torch.stack(outputs,1)

    def forward(self,cache,q):
        mem=self.memory(cache);idx=self.rank(mem,q).argmax(1)
        return idx,self.decode(self.take(mem,idx)).argmax(2)


def prepare(m,data,path):
    train=[read(data,i) for i in (11,174)]
    trainrows=make_rows(train[0],NTRAIN//2,WIDTH,86001,[])+make_rows(train[1],NTRAIN//2,WIDTH,86003,[])
    x,q,y,ids,_=family(trainrows,817881)
    # Only base story is cached. All possible queries refer to that exact observed history.
    assert torch.equal(x[0],x[2]) and torch.equal(x[0],x[4])
    cache=features(m,x[0])
    q=q[0],q[2],q[4]; y=y[0],y[2],y[4]; ids=ids[[0,2,4]]
    digest=hashlib.sha256(b''.join(bytes(t.flatten().tolist()) for t in (x[0],*q,*y,*ids))).hexdigest()
    torch.save(dict(history=x[0],cache=cache,q=torch.stack(q),y=torch.stack(y),ids=ids,training_sha=digest,
                    writer=state_sha(m)),path)


def fit(net,data,seed,steps):
    t=time.monotonic()
    g=torch.Generator().manual_seed(seed+39641)
    opt=torch.optim.AdamW(net.parameters(),lr=.0025)
    trace=[]
    for j in range(steps):
        i=torch.randint(len(data['cache']),(32,),generator=g)
        cache=data['cache'][i]
        qq=data['q'][:,i]; yy=data['y'][:,i]; loc=data['ids'][:,i]
        mem=net.memory(cache)
        rec=F.cross_entropy(net.recon(mem).flatten(0,1),data['history'][i].flatten())
        m=mem.repeat(3,1,1)
        targets=yy.flatten(0,1)
        route=F.cross_entropy(net.rank(m,qq.flatten(0,1)),loc.flatten())
        z=net.decode(net.take(m,loc.flatten()),targets)
        keep=torch.ones_like(targets,dtype=torch.bool)
        keep[-len(i):,1:]=False
        dec=F.cross_entropy(z[keep],targets[keep])
        loss=.8*rec+route+dec
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        if (j+1)%150==0 or j==0 or j+1==steps:
            point=[j+1,float(rec.detach()),float(route.detach()),float(dec.detach())]
            trace.append(point);print(point,flush=True,file=__import__('sys').stderr)
    return dict(trace=trace,seconds=time.monotonic()-t,steps=steps)


@torch.no_grad()
def answers(m,head,x,q=None):
    # Explicit dispatch: unknown/application-inferred questions are NOT auto-enabled.
    if q is None:
        l,z=greedy(m,x,8)
        return None,z,l
    if head is None:
        # Trim only batch padding, keep the entire observed question, and append one answer separator.
        lengths=torch.where(q!=SPACE,torch.arange(q.shape[1])[None,:]+1,0).amax(1)
        tok=torch.empty(len(x),5,dtype=torch.long)
        logits=torch.empty(len(x),len(VOCAB))
        for n in lengths.unique().tolist():
            i=torch.where(lengths==n)[0]
            frame=torch.cat((x[i],q[i,:n],torch.full((len(i),1),SPACE)),1)
            logits[i],tok[i]=greedy(m,frame,5)
        return None,tok,logits
    parts=[]
    for xx,qq in zip(x.split(128),q.split(128),strict=True):
        parts.append(head(features(m,xx),qq))
    a,b=[torch.cat(t) for t in zip(*parts,strict=True)]
    return a,b,None


def display(rows):
    return [''.join(VOCAB[j] for j in row) for row in rows.tolist()]


@torch.no_grad()
def eval_panel(m,head,text,training,ident,paraphrase,n):
    xx=make_rows(text,n,WIDTH,80179+23*ident+101*paraphrase,training)
    x,q,y,truth,near=family(xx,30258+51*ident+19*paraphrase,True,paraphrase)
    in_x,in_q=torch.cat(x),torch.cat(q)
    cache=features(m,in_x)
    vals=[];oracle=[]; phase=[]
    for k,qq,aa in zip(cache.split(128),in_q.split(128),truth.flatten().split(128),strict=True):
        mm=head.memory(k); ii=head.rank(mm,qq).argmax(1)
        vals.append(ii)
        phase.append(head.decode(head.take(mm,ii)).argmax(2))
        oracle.append(head.decode(head.take(mm,aa)).argmax(2))
    picked,pred,oracle=[torch.cat(z).split(n) for z in (vals,phase,oracle)]
    off_value=answers(m,None,in_x,in_q)[1].split(n)
    def score(rows,idx):
        hit=[(a==b).all(1) for a,b in zip(rows[:4],y[:4],strict=True)]
        ok=hit[0]
        return dict(
            exact=ok.tolist(), target_edit=(ok&hit[1]).tolist(), query_flip=(ok&hit[2]).tolist(),
            joint=(ok&hit[1]&hit[2]).tolist(),
            decoy_preserved=(rows[0]==rows[3]).all(1).tolist(),
            missing_role=(rows[4][:,0]==DOT).tolist(),
            deleted_answer=(rows[5][:,0]==DOT).tolist(),
            route=None if idx is None else [(a==b).tolist() for a,b in zip(idx,truth,strict=True)],
            generated=[display(r) for r in rows],
        )
    return dict(near=near,expected=[display(r) for r in y],on=score(pred,picked),off=score(off_value,None),
                oracle=score(oracle,None),addresses=truth.tolist(),chosen=[i.tolist() for i in picked])


@torch.no_grad()
def prose_controls(m,head,text,n,seed):
    source=encode(windows(text,n,72,seed))
    target=source[:,64:]
    _,z,l=answers(m,None,source[:,:64])
    _,w,k=answers(m,head,source[:,:64])
    assert torch.equal(z,w) and torch.equal(l,k)
    return dict(rows=n, logits_and_tokens_identical=True, first_nll=float(F.cross_entropy(l,target[:,0])),
                mean_exact_prefix=float((z==target).long().cumprod(1).sum(1).float().mean()))


def main(a):
    torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    torch.use_deterministic_algorithms(True)
    m,writer=backbone('C',C_SEED)
    if a.prepare:
        prepare(m,a.data,a.cache)
        return
    data=torch.load(a.cache,map_location='cpu',weights_only=True)
    before=state_sha(m);assert before==data['writer']
    torch.manual_seed(a.seed)
    net=NarrativeReader(data['cache'].shape[-1])
    if a.load:
        ck=torch.load(a.load,map_location='cpu',weights_only=True)
        assert ck['writer_sha']==writer and ck['seed']==a.seed
        net.load_state_dict(ck['head'])
        learned=None
    else:
        learned=fit(net,data,a.seed,6 if a.smoke else NSTEPS)
    if a.save:
        assert not a.smoke and not a.load
        torch.save(dict(writer_sha=writer,seed=a.seed,head=net.state_dict(),steps=NSTEPS),a.save)
    net.eval()
    train=[read(a.data,i) for i in (11,174)]
    results={}
    for ident in ((36,) if a.smoke else (36,*BOOKS)):
        text=read_book(a.data,ident)
        n=8 if a.smoke else NHELD
        results[ident]=dict(prose=prose_controls(m,net,text,n,6971+ident),
            familiar=eval_panel(m,net,text,train,ident,False,n),
            paraphrase=eval_panel(m,net,text,train,ident,True,n))
    assert before==state_sha(m)
    print(json.dumps(dict(seed=a.seed,writer_sha=writer,head_parameters=sum(p.numel() for p in net.parameters()),
                          training_sha=data['training_sha'],train=learned,smoke=a.smoke,results=results),allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--seed',type=int,choices=SEEDS,default=SEEDS[0])
    p.add_argument('--prepare',action='store_true')
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--save',type=Path)
    p.add_argument('--load',type=Path)
    main(p.parse_args())
