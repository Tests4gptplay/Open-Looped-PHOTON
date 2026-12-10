"""Deterministic pure-text C trainer; atomic latest checkpoints with optimizer and RNG."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time

import torch
from torch.nn import functional as F

from c_text_llm import TextC

ROOT=Path(__file__).resolve().parents[1]


def gutenberg(path):
    raw=path.read_bytes().decode('utf-8-sig').replace('\r\n','\n')
    m=list(re.finditer(r'^\*\*\* (?:START|END) OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*',raw,re.I|re.M))
    if len(m)==2:
        raw=raw[m[0].end():m[-1].start()].strip()
    return raw


def codec(conf, path):
    if conf['vocab_size']==257:
        if path is not None:raise ValueError('byte pilot does not accept a different tokenizer')
        return (lambda text:list(text.encode('utf-8'))),'utf8-bytes-257'
    if path is None:raise ValueError('supply the pinned Qwen tokenizer.json for the 0.6B geometry')
    from tokenizers import Tokenizer
    token=Tokenizer.from_file(str(path))
    if token.get_vocab_size()>conf['vocab_size']:raise ValueError('tokenizer exceeds model vocabulary')
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    pin=conf.get('tokenizer_json_sha256')
    if pin is not None and pin!=sha:raise ValueError('tokenizer.json does not match the pinned model revision')
    return (lambda text:token.encode(text,add_special_tokens=False).ids),sha


def dataset(paths,tokenize):
    ids=[]; hashlist=[]
    for p in paths:
        text=gutenberg(p); digest=hashlib.sha256(p.read_bytes()).hexdigest()
        ids.append(torch.tensor(tokenize(text),dtype=torch.long)); hashlist.append([p.name,digest])
    return ids,hashlist


@torch.inference_mode()
def held(m, corpora, context, refinement, device, count=96):
    m.eval();a={}
    g=torch.Generator().manual_seed(771039)
    for j,source in enumerate(corpora):
        i=torch.randperm(len(source)-context+1,generator=g)[:count]
        xs=source[i[:,None]+torch.arange(context)[None,:]]
        losses=[]
        for p in xs.split(4):
            x=p.to(device)
            l=m(x,refinements=refinement)
            losses.append(F.cross_entropy(l.float().flatten(0,1),x.flatten(),reduction='none').reshape(x.shape)[:,1:].cpu())
        z=torch.cat(losses)
        a[j]=dict(nll=float(z.mean()),scored_tokens=z.numel())
    return a


def dump_atomic(doc,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.partial')
    with open(temp,'wb') as f:
        torch.save(doc,f);f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def main(a):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.set_num_threads(a.threads)
    torch.use_deterministic_algorithms(True)
    conf=json.loads(a.config.read_text())
    if a.meta:
        with torch.device('meta'): m=TextC(conf)
        n=sum(p.numel() for p in m.parameters())
        if 'expected_unique_parameters' in conf:assert n==conf['expected_unique_parameters']
        print(json.dumps(dict(parameters=n,meta_only=True,checkpoint_created=False)));return
    if not a.train or not a.held or not a.save:raise ValueError('training requires --train, --held and --save')
    if a.context<8 or a.batch<1 or a.steps<1 or a.save_every<1:raise ValueError('invalid training dimensions')
    if a.device=='cuda' and not torch.cuda.is_available():raise ValueError('CUDA/ROCm is not available')
    if conf['vocab_size']>257 and a.device!='cuda':raise ValueError('large target GPU pilot is intentionally not launched on CPU')
    dtype=torch.bfloat16 if a.device=='cuda' and a.bf16 else None
    encode,toksha=codec(conf,a.tokenizer)
    tr,fit_sha=dataset(a.train,encode);te,eval_sha=dataset(a.held,encode)
    assert len({x[1] for x in fit_sha+eval_sha})==len(fit_sha)+len(eval_sha)
    assert min(map(len,tr+te))>a.context
    manifest=dict(train=fit_sha,held=eval_sha,tokenizer=toksha)
    sig=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    recipe=dict(batch=a.batch,context=a.context,learning_rate=a.lr,device=a.device,bf16=bool(dtype))
    torch.manual_seed(a.seed)
    m=TextC(conf).to(a.device)
    opt=torch.optim.AdamW(m.parameters(),lr=a.lr,weight_decay=.01)
    rng=torch.Generator().manual_seed(a.seed+43119)
    phase=0;trace=[]; tokens=0; start=time.monotonic()
    if a.resume:
        ck=torch.load(a.resume,map_location='cpu',weights_only=True)
        assert (conf,recipe,sig,a.seed,a.refinements)==(ck['config'],ck['recipe'],ck['data_sha'],ck['seed'],ck['refinements'])
        phase=ck['step'];m.load_state_dict(ck['model'],strict=True);opt.load_state_dict(ck['optimizer'])
        rng.set_state(ck['sampling_rng']);torch.set_rng_state(ck['torch_rng'])
        if a.device=='cuda':torch.cuda.set_rng_state_all(ck['cuda_rng'])
        trace=ck['train_trace']; tokens=ck['tokens']; before=ck['held_initial']
    else:
        before=held(m,te,a.context,a.refinements,a.device)
    assert a.steps>phase
    def record(step,now=None):
        return dict(format='text-c-train-v1',config=conf,recipe=recipe,model=m.state_dict(),optimizer=opt.state_dict(),
            step=step,seed=a.seed,refinements=a.refinements,held_initial=before,held_latest=now,
            data_sha=sig,data_manifest=manifest,sampling_rng=rng.get_state(),torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if a.device=='cuda' else None,tokens=tokens,train_trace=trace)
    m.train()
    for j in range(phase,a.steps):
        src=tr[j%len(tr)]
        pos=torch.randint(len(src)-a.context+1,(a.batch,),generator=rng)
        x=src[pos[:,None]+torch.arange(a.context)[None,:]].to(a.device)
        with torch.autocast(device_type=a.device,dtype=dtype,enabled=dtype is not None):
            logits=m(x,refinements=a.refinements)
            loss=F.cross_entropy(logits[:,1:].float().flatten(0,1),x[:,1:].flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(m.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        tokens+=a.batch*(a.context-1)
        if j==0 or (j+1)%40==0 or j+1==a.steps:
            trace.append([j+1,float(loss.detach()),float(grad.detach())])
            print(trace[-1],file=__import__('sys').stderr,flush=True)
        if (j+1)%a.save_every==0 and j+1!=a.steps:
            dump_atomic(record(j+1),a.save)
    after=held(m,te,a.context,a.refinements,a.device)
    dump_atomic(record(a.steps,after),a.save)
    print(json.dumps(dict(parameters=sum(p.numel() for p in m.parameters()),step=a.steps,started_at=phase,tokens=tokens,
        seed=a.seed,refinements=a.refinements,data_sha=sig,held_initial=before,held_final=after,seconds=time.monotonic()-start),
        allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=ROOT/'configs/c_text_cpu_pilot.json')
    p.add_argument('--tokenizer',type=Path)
    p.add_argument('--train',type=Path,nargs='+')
    p.add_argument('--held',type=Path,nargs='+')
    p.add_argument('--save',type=Path);p.add_argument('--resume',type=Path)
    p.add_argument('--steps',type=int,default=240);p.add_argument('--save-every',type=int,default=40)
    p.add_argument('--context',type=int,default=96);p.add_argument('--batch',type=int,default=12)
    p.add_argument('--seed',type=int,default=14017);p.add_argument('--refinements',type=int,default=2)
    p.add_argument('--threads',type=int,default=1);p.add_argument('--lr',type=float,default=.002)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--bf16',action='store_true');p.add_argument('--meta',action='store_true')
    main(p.parse_args())
