"""Paired 0.6B CPU corpus expansion with frozen book split and staged holdout curves."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import resource
import statistics
import time

import torch
from torch.nn import functional as F

from train_c_text import TextC, codec, dataset
from c_text_cpu_context_extension import report_write

TRAIN = (11,174,1342,1661,2701,345,219,120,43,35,55,829,236,215,1184,2600,2554)
HELD = (98,74,84,1260)
BASE = {0:'f107b04b2d8808ed250fbb4894580b474990a8833e4995bcc7043be75087b70a',
        2:'517d9c0b048c158946347eaa2a3a92a0e2e8f2b4b15a449893b5e28810ec8d93'}
CONTEXT = 128

def digest(v):
    return hashlib.sha256(v.numpy().tobytes()).hexdigest()

def author(path):
    text=path.read_bytes().decode('utf-8-sig')
    m=re.search(r'^Author:\s*(.+)$',text,re.M)
    if not m: raise ValueError(f'unknown author: {path.name}')
    return m.group(1).strip()

def freeze(a):
    conf=json.loads(a.config.read_text())
    encode, tok=codec(conf,a.data/'tokenizer.json')
    paths=[a.data/f'{n}.txt' for n in (*TRAIN,*HELD)]
    all_tokens, sha=dataset(paths,encode)
    assert len({e[1] for e in sha})==len(paths)
    names=[author(p) for p in paths]
    assert not set(x.casefold() for x in names[:len(TRAIN)]) & set(x.casefold() for x in names[len(TRAIN):])
    records={}
    for n,t,h,nm in zip((*TRAIN,*HELD),all_tokens,sha,names,strict=True):
        records[n]=dict(book=n,author=nm,sha256=h[1],tokens=len(t),token_sha256=digest(t),
                        url=f'https://www.gutenberg.org/ebooks/{n}')
    mapped=dict(zip((*TRAIN,*HELD),all_tokens,strict=True))
    train_pool=[(n,j) for n in TRAIN for j in range(0,len(mapped[n])-CONTEXT+1,CONTEXT)]
    if len(train_pool)<a.steps: raise ValueError('more steps than unique train windows')
    rng=random.Random(488193)
    rng.shuffle(train_pool)
    eval_rng=random.Random(827410)
    train=[]
    held={}
    for n,j in train_pool[:a.steps]:
        train.append(dict(book=n,offset=j,input_sha256=digest(mapped[n][j:j+CONTEXT])))
    for n in HELD:
        held[n]=[]
        offline=list(range(0,len(mapped[n])-CONTEXT+1,CONTEXT))
        for j in sorted(eval_rng.sample(offline,a.eval_windows)):
            held[n].append(dict(book=n,offset=j,input_sha256=digest(mapped[n][j:j+CONTEXT])))
    assert not {x['input_sha256'] for x in train} & {x['input_sha256'] for rows in held.values() for x in rows}
    result=dict(format='text-c-corpus-scale-manifest-v1',context=CONTEXT,tokenizer_sha256=tok,
        train_books=list(TRAIN),held_books=list(HELD),books=records,training=train,held=held,
        candidate_training_windows=len(train_pool),candidates_scored_tokens=len(train_pool)*(CONTEXT-1),
        whole_train_tokens=sum(records[n]['tokens'] for n in TRAIN),
        whole_held_tokens=sum(records[n]['tokens'] for n in HELD))
    if a.manifest.exists():
        with a.manifest.open() as f: assert json.loads(json.dumps(result))==json.load(f)
    else:
        report_write(a.manifest,result)
    print(json.dumps({k:result[k] for k in ('whole_train_tokens','whole_held_tokens','candidate_training_windows')}),
          flush=True)

@torch.inference_mode()
def evaluate(model, tokens, held, refine):
    model.eval()
    out={}
    for n,blocks in held.items():
        losses=[]
        for s in range(0,len(blocks),2):
            x=torch.stack([tokens[int(n)][row['offset']:row['offset']+CONTEXT] for row in blocks[s:s+2]])
            y=model(x,refinements=refine)
            value=F.cross_entropy(y[:,1:].flatten(0,1),x[:,1:].flatten(),reduction='none')
            losses.extend(map(float,value.reshape(x.size(0),CONTEXT-1).mean(-1)))
        out[n]=dict(window_nll=losses,mean_nll=statistics.mean(losses),scored_tokens=len(losses)*(CONTEXT-1))
    return out

def run(a):
    m=json.loads(a.manifest.read_text())
    assert m['context']==CONTEXT and m['train_books']==list(TRAIN) and m['held_books']==list(HELD)
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with a.checkpoint.open('rb') as f: cksha=hashlib.file_digest(f,'sha256').hexdigest()
    assert cksha==BASE[a.refinements]
    ck=torch.load(a.checkpoint,weights_only=True,mmap=True,map_location='cpu')
    conf,base=ck['config'],ck['report']
    assert ck['step']==20 and base['seed']==14017 and base['refinements']==a.refinements
    assert base['optimizer']=='torch.optim.Adafactor'
    with torch.device('meta'): model=TextC(conf)
    model.load_state_dict(ck['model'],strict=True,assign=True)
    assert sum(p.numel() for p in model.parameters())==604_438_528
    opt=torch.optim.Adafactor(model.parameters(),lr=base['lr'],foreach=False)
    opt.load_state_dict(ck['optimizer'])
    torch.set_rng_state(ck['torch_rng'])
    base_optimizer_step=[int(p['step'].item()) for p in opt.state.values()]
    assert set(base_optimizer_step)=={20}
    encode,tok=codec(conf,a.data/'tokenizer.json')
    assert tok==m['tokenizer_sha256']
    order=(*TRAIN,*HELD)
    seq, sha=dataset([a.data/f'{n}.txt' for n in order], encode)
    tokens=dict(zip(order,seq,strict=True))
    for n,t,h in zip(order,seq,sha,strict=True):
        assert (h[1],digest(t),len(t))==(m['books'][str(n)]['sha256'],m['books'][str(n)]['token_sha256'],m['books'][str(n)]['tokens'])
    for row in m['training']+[x for v in m['held'].values() for x in v]:
        assert digest(tokens[row['book']][row['offset']:row['offset']+CONTEXT])==row['input_sha256']
    refine=a.refinements
    result=dict(format='text-c-corpus-scale-run-v1',status='in_progress',refinements=refine,
                cpu_threads=a.threads,parameters=604_438_528,base_step=20,base_sha256=cksha,
                manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
                context=CONTEXT,optimizer=base['optimizer'],lr=base['lr'],target_updates=len(m['training']),
                trace=[],evaluations={},output_weights_saved=False)
    total=0.0
    def evaluate_at(i):
        opt.zero_grad(set_to_none=True)
        result['evaluations'][str(i)]=dict(trained_tokens=i*(CONTEXT-1),active_train_s=total,
                                               by_book=evaluate(model,tokens,m['held'],refine))
        report_write(a.out,result)
        print(json.dumps({'completed_updates':i,'train_s':total,
             'nll':[v['mean_nll'] for v in result['evaluations'][str(i)]['by_book'].values()]}),flush=True)
        model.train()
    evaluate_at(0)
    for i,row in enumerate(m['training'],1):
        v=tokens[row['book']][row['offset']:row['offset']+CONTEXT].unsqueeze(0)
        opt.zero_grad(set_to_none=True)
        t=time.monotonic()
        y=model(v,refinements=refine)
        loss=F.cross_entropy(y[:,1:].flatten(0,1),v[:,1:].flatten())
        if not torch.isfinite(loss): raise RuntimeError('nonfinite training loss')
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        duration=time.monotonic()-t
        total+=duration
        result['trace'].append(dict(update=i,input_sha256=row['input_sha256'],nll=float(loss.detach()),
            grad_norm=float(grad),active_train_s=total,step_s=duration,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        del y,loss
        if i in (16,32,64,96,128,192,256) or i==len(m['training']):
            evaluate_at(i)
        elif i%4==0:
            report_write(a.out,result)
    result['status']='complete'
    result['median_step_s_excluding_first']=statistics.median(x['step_s'] for x in result['trace'][1:])
    report_write(a.out,result)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('freeze','run'))
    for k in ('data','manifest'): p.add_argument('--'+k,required=True,type=Path)
    for k in ('config','checkpoint','out'): p.add_argument('--'+k,type=Path)
    p.add_argument('--threads',type=int,default=8)
    p.add_argument('--refinements',type=int,choices=(0,2))
    p.add_argument('--steps',type=int,default=256)
    p.add_argument('--eval-windows',type=int,default=16)
    a=p.parse_args()
    if a.mode=='freeze':
        if not a.config or a.steps<16 or a.eval_windows<4: p.error('bad freeze options')
        freeze(a)
    else:
        if a.refinements is None or not a.checkpoint or not a.out: p.error('incomplete run options')
        run(a)
