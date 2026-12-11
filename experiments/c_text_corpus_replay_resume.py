"""Checkpointed no-Loop corpus replay using a verified step-20 pilot."""
import argparse
import gc
import hashlib
import json
import os
import resource
import statistics
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from c_text_corpus_scale import CONTEXT, HELD, TRAIN, digest, evaluate
from c_text_cpu_context_extension import report_write
from train_c_text import TextC, codec, dataset, dump_atomic


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()



def verify_manifest_extension(previous, current, stored_sha256):
    """Require append-only addition to the exact pinned preceding manifest."""
    if sha(previous) != stored_sha256:
        raise ValueError("previous manifest does not match the checkpoint")
    old = json.loads(previous.read_text())
    new = json.loads(current.read_text())
    before, after = old.pop("training"), new.pop("training")
    if old != new or len(after) <= len(before) or after[:len(before)] != before:
        raise ValueError("new manifest must append windows without changing the previous budget or holdouts")
    return len(before)


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    m=json.loads(a.manifest.read_text())
    meta=sha(a.manifest)
    assert m['context']==CONTEXT and m['train_books']==list(TRAIN) and m['held_books']==list(HELD)
    if a.resume:
        ck=torch.load(a.resume,weights_only=True,map_location='cpu',mmap=True)
        assert ck['format']=='text-c-replay-resume-v1'
        r=ck['result']
        if r['cpu_threads'] != a.threads:
            if not a.allow_thread_transition:
                raise ValueError("CPU thread count changed without explicit permission")
            r.setdefault('cpu_thread_transitions', []).append(dict(
                after_update=len(r['trace']), previous=r['cpu_threads'], current=a.threads))
            r['cpu_threads'] = a.threads
        if meta != r['manifest_sha256']:
            if a.previous_manifest is None:
                raise ValueError("resume manifest changed without an explicit previous manifest")
            old_sha = r['manifest_sha256']
            old_size = verify_manifest_extension(a.previous_manifest, a.manifest, old_sha)
            assert len(r['trace']) == r['target_updates'] == old_size
            r.setdefault('manifest_history', []).append(dict(
                previous_sha256=old_sha, new_sha256=meta, effective_after_update=old_size,
                previous_target=old_size, new_target=len(m['training'])))
            r.update(manifest_sha256=meta,target_updates=len(m['training']))
        assert ck['torch_version']==str(torch.__version__)
        cursor=len(r['trace'])
        assert ck['step']==20+cursor
        assert [x['input_sha256'] for x in r['trace']]==[x['input_sha256'] for x in m['training'][:cursor]]
        assert r['refinements']==0 and r['parameters']==604_438_528
    else:
        ver=json.loads(a.pilot_verification.read_text())
        base=sha(a.pilot)
        assert ver['trace_exact'] and ver['held_exact'] and ver['step']==20
        assert ver['checkpoint_sha256']==base
        ck=torch.load(a.pilot,weights_only=True,map_location='cpu',mmap=True)
        p=ck['report']
        assert ck['step']==20 and p['refinements']==0 and p['seed']==14017
        assert p['optimizer']=='torch.optim.Adafactor' and p['lr']==.002
        cursor=0
        r=dict(format='text-c-corpus-scale-run-v1',status='in_progress',refinements=0,cpu_threads=a.threads,
               parameters=604_438_528,base_step=20,base_sha256=base,manifest_sha256=meta,
               context=CONTEXT,optimizer=p['optimizer'],lr=p['lr'],target_updates=len(m['training']),
               trace=[],evaluations={},output_weights_saved=False)
    assert cursor<a.until<=len(m['training'])
    conf=ck['config']
    with torch.device('meta'):
        model=TextC(conf)
    model.load_state_dict(ck['model'],strict=True,assign=True)
    assert sum(p.numel() for p in model.parameters())==r['parameters']
    opt=torch.optim.Adafactor(model.parameters(),lr=r['lr'],foreach=False)
    opt.load_state_dict(ck['optimizer'])
    assert {int(p['step'].item()) for p in opt.state.values()}=={20+cursor}
    torch.set_rng_state(ck['torch_rng'])
    del ck
    enc,tok=codec(conf,a.data/'tokenizer.json')
    assert tok==m['tokenizer_sha256']
    order=(*TRAIN,*HELD)
    seq,hashes=dataset([a.data/f'{n}.txt' for n in order],enc)
    tokens=dict(zip(order,seq,strict=True))
    for n,t,h in zip(order,seq,hashes,strict=True):
        b=m['books'][str(n)]
        assert (h[1],digest(t),len(t))==(b['sha256'],b['token_sha256'],b['tokens'])
    for row in m['training']+[j for rows in m['held'].values() for j in rows]:
        x=tokens[row['book']][row['offset']:row['offset']+CONTEXT]
        assert digest(x)==row['input_sha256']
    total=r['trace'][-1]['active_train_s'] if cursor else 0.
    r.update(status='in_progress',output_weights_saved=bool(cursor))
    def score(i):
        opt.zero_grad(set_to_none=True)
        r['evaluations'][str(i)]=dict(trained_tokens=i*(CONTEXT-1),
                      active_train_s=total,by_book=evaluate(model,tokens,m['held'],0))
        report_write(a.out,r)
        print(json.dumps(dict(evaluated=i,means=[x['mean_nll'] for x in r['evaluations'][str(i)]['by_book'].values()])),flush=True)
    if cursor==0:
        score(0)
    model.train()
    for i,row in enumerate(m['training'][cursor:a.until],cursor+1):
        x=tokens[row['book']][row['offset']:row['offset']+CONTEXT].unsqueeze(0)
        t=time.monotonic()
        opt.zero_grad(set_to_none=True)
        y=model(x,refinements=0)
        loss=F.cross_entropy(y[:,1:].flatten(0,1),x[:,1:].flatten())
        if not torch.isfinite(loss):
            raise ValueError('nonfinite loss')
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        dt=time.monotonic()-t
        total+=dt
        r['trace'].append(dict(update=i,input_sha256=row['input_sha256'],nll=float(loss),
            grad_norm=float(grad),active_train_s=total,step_s=dt,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        del y,loss,grad
        if i in (16,32,64,96,128,192,256,384,512,768,1024,1536,2048,3072,4096,6144) or i==len(m['training']):
            score(i)
            model.train()
        elif i%4==0:
            report_write(a.out,r)
    opt.zero_grad(set_to_none=True)
    gc.collect()
    r.update(status='complete' if a.until==len(m['training']) else 'paused',output_weights_saved=True)
    r['median_step_s_excluding_first']=statistics.median([t['step_s'] for t in r['trace'][1:]] or [r['trace'][0]['step_s']])
    pending=a.save.with_suffix(a.save.suffix+'.prepared')
    published_seal=a.save.with_suffix(a.save.suffix+'.json')
    pending_seal=pending.with_suffix(pending.suffix+'.json')
    dump_atomic(dict(format='text-c-replay-resume-v1',step=20+a.until,config=conf,
        model=model.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),
        torch_version=str(torch.__version__),result=r),pending)
    ck_hash=sha(pending)
    header=torch.load(pending,weights_only=True,map_location='cpu',mmap=True)
    assert header['step']==20+a.until and header['result']['trace']==r['trace']
    report_write(pending_seal,dict(cursor=a.until,sha256=ck_hash,size=pending.stat().st_size))
    with pending_seal.open('rb') as f:
        os.fsync(f.fileno())
    os.replace(pending,a.save)
    os.replace(pending_seal,published_seal)
    fd=os.open(a.save.parent,os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    report_write(a.out,r)
    print(json.dumps(dict(verified_checkpoint=a.until,sha256=ck_hash)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('data','manifest','out','save'):
        p.add_argument('--'+name,required=True,type=Path)
    for name in ('pilot','pilot-verification','resume','previous-manifest'):
        p.add_argument('--'+name,type=Path)
    p.add_argument('--until',required=True,type=int)
    p.add_argument('--threads',default=8,type=int)
    p.add_argument('--allow-thread-transition',action='store_true')
    a=p.parse_args()
    if bool(a.resume)==bool(a.pilot):
        p.error('specify exactly one of --pilot, --resume')
    if a.pilot and (not a.pilot_verification or a.save.resolve()==a.pilot.resolve()):
        p.error('preserve the pilot; supply its verification report')
    if a.previous_manifest and not a.resume:
        p.error('--previous-manifest requires --resume')
    if a.resume:
        now=(a.resume.stat().st_size,sha(a.resume))
        published=a.resume.with_suffix(a.resume.suffix+'.json')
        prepared=a.resume.with_suffix(a.resume.suffix+'.prepared.json')
        for tag in (published,prepared):
            if tag.is_file():
                seal=json.loads(tag.read_text())
                if now==(seal['size'],seal['sha256']):
                    if tag==prepared:
                        os.replace(prepared,published)
                    break
        else:
            p.error('resume checkpoint failed seal verification')
    run(a)
