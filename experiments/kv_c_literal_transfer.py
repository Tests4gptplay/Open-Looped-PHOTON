"""Known-address, lexicon-free reconstruction from a pinned C cache."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import string
import time

import torch
from torch import nn
from torch.nn import functional as F

from kv_anchor_suffix_tune import novel
from kv_bc_matched_reader import VOCAB, backbone, encode, features, read, state_sha
from kv_c_narrative_retrieval import C_SEED, HELD as REAL_NAMES, TRAIN as PRIOR_NAMES, WIDTH, family, make_rows

BOOKS={
 1232:'33496a305f7a4b933784fb5aec95f920fbc3d4687794817e4cc444aa6578d2e4',
 1998:'0854ebabe235d46c8e5e099418c5189b1df0848898c552009b70d924b9065d05',
}
SEEDS=(10103,10139,10163)
TRAIN_N=3584
TEST_N=192
STEPS=2100
SIZES={'small':96,'wide':320}
ALPHABET=string.ascii_lowercase
LETTER=encode([ALPHABET])[0]


def words(n,seed,excluded):
    rng=random.Random(seed)
    out=[]; blocked=set(excluded)
    while len(out)<n:
        a=''.join(rng.choices(ALPHABET,k=4))
        if a not in blocked:
            blocked.add(a);out.append(a)
    return out


PSEUDO=tuple(words(2*TEST_N*4,991855,REAL_NAMES+PRIOR_NAMES))


def replace_name(x,pos,y):
    out=x.clone()
    out[torch.arange(len(x))[:,None],pos[:,None]+torch.arange(4)]=y
    return out


def training_cases(data):
    tr=[read(data,n) for n in (11,174)]
    count=TRAIN_N//2
    xx=make_rows(tr[0],count,WIDTH,773414,[])+make_rows(tr[1],count,WIDTH,851543,[])
    h,_,_,loc,_=family(xx,407917)
    y=encode(words(2*TRAIN_N,568715,PSEUDO+REAL_NAMES+PRIOR_NAMES))
    a,b=y.split(TRAIN_N)
    one,two=loc[0],loc[2]
    x=replace_name(replace_name(h[0],one,a),two,b)
    return x,(one,two),(a,b)


def key_window(kv,p):
    n,w,d=kv.shape
    pos=p[:,None]+torch.arange(4)[None,:]
    slot=pos//4
    get=slot[:,:,None]+torch.tensor([-1,0,1])[None,None,:]
    assert int(get.min())>=0 and int(get.max())<w
    payload=kv[torch.arange(n)[:,None,None],get].flatten(2)
    offset=F.one_hot(pos%4,4).to(payload.dtype)
    return torch.cat((payload,offset),2)


def pack(t):
    return bytes(t.flatten().tolist())


@torch.no_grad()
def prepare(model,root,path):
    x,loc,y=training_cases(root)
    all_data=[]
    for lo in range(0,len(x),96):
        i=slice(lo,lo+96)
        kv=features(model,x[i])
        all_data.append(torch.cat([key_window(kv,p[i]) for p in loc]))
    target=torch.cat([torch.cat([v[lo:lo+96] for v in y]) for lo in range(0,len(x),96)])
    digest=hashlib.sha256(b''.join(pack(t) for t in (x,*loc,*y))).hexdigest()
    torch.save(dict(train=torch.cat(all_data),labels=target,fit_hash=digest,writer=state_sha(model)),path)


class Decoder(nn.Module):
    def __init__(self,dim,width):
        super().__init__()
        self.norm=nn.LayerNorm(dim)
        self.stem=nn.Linear(dim,width)
        self.mid=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width),nn.GELU())
        # It is a literal alphabet classifier, not an unconstrained prose decoder.
        self.end=nn.Linear(width,26)

    def forward(self,x):
        y=F.gelu(self.stem(self.norm(x)))
        return self.end(y+self.mid(y))


def fit(head,cache,seed,smoke):
    g=torch.Generator().manual_seed(seed+98564)
    opt=torch.optim.AdamW(head.parameters(),lr=.002,weight_decay=.01)
    ds=hashlib.sha256(); trace=[]
    x,y=cache['train'],cache['labels']
    steps=4 if smoke else STEPS
    start=time.monotonic()
    for j in range(steps):
        i=torch.randint(len(x),(96,),generator=g)
        ds.update(b''.join(z.to_bytes(4,'little') for z in i.tolist()))
        z=head(x[i])
        loss=F.cross_entropy(z.flatten(0,1),y[i].flatten())
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(),2.,error_if_nonfinite=True);opt.step()
        if (j+1)%150==0 or j==0 or j+1==steps:
            tr=[j+1,float(loss.detach()),float((z.argmax(2)==y[i]).all(1).float().mean())]
            trace.append(tr);print(tr,flush=True,file=__import__('sys').stderr)
    return dict(steps=steps,trace=trace,index_sha=ds.hexdigest(),seconds=time.monotonic()-start)


def held_cases(root,i,mode,n):
    txt=novel(root/f'{i}.txt',BOOKS[i]); tr=[read(root,j) for j in (11,174)]
    xx=make_rows(txt,n,WIDTH,286121+31*i+17*(mode=='pseudo'),tr)
    hx,_,yy,loc,near=family(xx,921535+11*i+19*(mode=='pseudo'),held=True)
    first,other=loc[0],loc[2]
    if mode=='real':
        a,edit,b,foil=[y[:,:4] for y in (yy[0],yy[1],yy[2],yy[0])]
        # The previous family supplies independently resampled actual names, used for both pair orientations.
        q=torch.arange(n)
        variant=hx[3][q[:,None],other[:,None]+torch.arange(4)]
    else:
        k=tuple(BOOKS).index(i)*TEST_N*4
        a,edit,b,variant=encode(PSEUDO[k:k+4*n]).split(n)
    base=replace_name(replace_name(hx[0],first,a),other,b)
    # Additional matched one-character edit, balanced by character phase.
    index=torch.arange(n)%4
    rng=torch.Generator().manual_seed(i+66531)
    single=a.clone(); row=torch.arange(n)
    single[row,index]=(single[row,index]+torch.randint(1,26,(n,),generator=rng))%26
    # Ensure even one-letter test counterfactuals were never put into fit.
    # Resolve deterministically within the same phase rather than moving the label or discarding a hard row.
    trained=set(words(2*TRAIN_N,568715,PSEUDO+REAL_NAMES+PRIOR_NAMES))
    for j in range(n):
        def contains():
            return ''.join(ALPHABET[t] for t in single[j].tolist()) in trained or torch.equal(single[j],a[j])
        while contains():
            single[j,index[j]]=(single[j,index[j]]+1)%26
    xone=replace_name(base,first,single)
    xall=replace_name(base,first,edit)
    dec=replace_name(base,other,variant)
    assert (base!=xone).sum(1).eq(1).all() and (base!=xall).any(1).all()
    assert (base!=dec).any(1).all()
    if mode=='real':
        assert set(''.join(ALPHABET[t] for t in label) for label in a.tolist())<=set(REAL_NAMES)
    return [base,xone,xall,dec],[a,single,edit,a],first,other,near,index


@torch.no_grad()
def capture_held(m,root,path,smoke=False):
    n=8 if smoke else TEST_N
    all_sets={}
    for ident in BOOKS:
        all_sets[ident]={}
        for mode in ('real','pseudo'):
            x,y,first,other,near,index=held_cases(root,ident,mode,n)
            bank=features(m,torch.cat(x)).split(n)
            phi=torch.stack([key_window(kv,first) for kv in bank])
            wrong=key_window(bank[0],other)
            # A deterministic decoy-position control; only target labels are evaluated.
            zero=phi[0].clone();zero[:,:,:-4]=0.
            digest=hashlib.sha256(b''.join(pack(t) for t in (*x,*y,first,other))).hexdigest()
            all_sets[ident][mode]=dict(phi=phi,wrong=wrong,zero=zero,y=torch.stack(y),phase=(first%4).tolist(),
                near=near,edited_index=index.tolist(),fixture_sha=digest)
    torch.save(dict(writer=state_sha(m),payload=all_sets),path)


@torch.no_grad()
def evaluate(head,blob):
    d={}
    for book,modes in blob['payload'].items():
        d[book]={}
        for mode,s in modes.items():
            n=s['phi'].shape[1]
            hit=head(s['phi'].flatten(0,1)).argmax(2).split(n)
            y=s['y']; keep=hit[0]==y[0]
            exact=[(p==t).all(1) for p,t in zip(hit,y,strict=True)]
            wrong=head(s['wrong']).argmax(2)
            zero=head(s['zero']).argmax(2)
            fmt=lambda t:[''.join(ALPHABET[z] for z in row) for row in t.tolist()]
            d[book][mode]=dict(fixture_sha=s['fixture_sha'],near=s['near'],phase=s['phase'],edited_index=s['edited_index'],
                expected=[fmt(p) for p in y],decoded=[fmt(p) for p in hit],wrong=fmt(wrong),zero=fmt(zero),
                char_accuracy=keep.float().mean(0).tolist(),exact=exact[0].tolist(),
                single_pair=(exact[0]&exact[1]).tolist(),independent_pair=(exact[0]&exact[2]).tolist(),
                decoy_same=(hit[0]==hit[3]).all(1).tolist())
    return d


def main(a):
    torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    torch.use_deterministic_algorithms(True)
    m,writer=backbone('C',C_SEED)
    if a.prepare:
        prepare(m,a.data,a.cache)
        capture_held(m,a.data,a.held,a.smoke)
        return
    train=torch.load(a.cache,map_location='cpu',weights_only=True)
    held=torch.load(a.held,map_location='cpu',weights_only=True)
    frozen=state_sha(m);assert train['writer']==held['writer']==frozen
    torch.manual_seed(a.seed)
    net=Decoder(train['train'].size(-1),SIZES[a.arm])
    run=fit(net,train,a.seed,a.smoke)
    if a.save:
        assert not a.smoke
        torch.save(dict(writer_sha=writer,seed=a.seed,arm=a.arm,weights=net.state_dict()),a.save)
    ret=evaluate(net.eval(),held)
    assert frozen==state_sha(m)
    print(json.dumps(dict(seed=a.seed,arm=a.arm,writer=writer,backbone_params=sum(p.numel() for p in m.parameters()),
        decoder_params=sum(p.numel() for p in net.parameters()),fit_hash=train['fit_hash'],fit=run,
        smoke=a.smoke,results=ret),allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--held',type=Path,required=True)
    p.add_argument('--arm',choices=tuple(SIZES),default='small')
    p.add_argument('--seed',type=int,choices=SEEDS,default=SEEDS[0])
    p.add_argument('--prepare',action='store_true')
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--save',type=Path)
    main(p.parse_args())
