"""Pinned-tokenizer TextC check: token NLL, real native generation and KV/timing."""
import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
from statistics import median

import torch
from torch.nn import functional as F

from c_text_llm import TextC
from c_text_llm_benchmark import native, timed
from train_c_text import codec, dataset


def metadata(ck):
    return [ck[k] for k in ('config','recipe','seed','step','tokens','data_sha','data_manifest')]


def attach(path, device, dtype):
    ck=torch.load(path,weights_only=True,map_location='cpu',mmap=True)
    with torch.device('meta'):
        model=TextC(ck['config'])
    model.to_empty(device=device).to(dtype=dtype)
    model.load_state_dict(ck['model'],strict=True)
    conf=metadata(ck)
    return model.eval(), conf, ck['refinements']


@torch.inference_mode()
def score_arm(model,books,ref,a,device):
    reviews=[]
    for j,book in enumerate(books):
        assert len(book)>=a.context+a.decode
        rng=torch.Generator().manual_seed(83231+j)
        starts=torch.randperm((len(book)-a.context-a.decode)//(a.context+a.decode)+1,generator=rng)[:a.rows]*(a.context+a.decode)
        assert len(starts)==a.rows
        chunks=book[starts[:,None]+torch.arange(a.context+a.decode)[None,:]]
        losses=[]; full=0
        for q in chunks.split(a.batch):
            q=q.to(device)
            logits=model(q[:,:a.context],refinements=ref)
            ce=F.cross_entropy(logits[:,1:].float().flatten(0,1),q[:,1:a.context].flatten(),reduction='none')
            losses.extend(ce.reshape(len(q),-1).sum(1).cpu().tolist())
            full+=int((native(model,model.prefill(q[:,:a.context]),ref,a.decode)[0] == q[:,a.context:]).all(1).sum())
        nll=sum(losses)/(a.rows*(a.context-1))
        typical=chunks[:1,:a.context].to(device)
        def generate(st,n):
            for _ in range(n):
                next=model.predict(st,ref).argmax(1,keepdim=True)
                st=model.accept(st,next)
            return st
        generate(model.prefill(typical),a.decode)
        ttft=[];pre=[];steady=[]
        for _ in range(a.repetitions):
            s,t=timed(device,lambda:model.prefill(typical));pre.append(t)
            _,t=timed(device,lambda:model.predict(model.prefill(typical),ref).argmax(1));ttft.append(t)
            old=model.cache_stats(s)
            first=generate(s,1)
            fin,t=timed(device,lambda:generate(first,a.decode-1));steady.append(t)
        n=a.context
        assert old['committed_groups']==n//4
        pred,z,_=native(model,s,ref,a.decode)
        teacher=model(torch.cat((typical,pred),1),refinements=ref)[:,n:]
        reviews.append(dict(nll_nats_per_token=nll,perplexity=math.exp(nll),exact_greedy_horizon=full/a.rows,
            native_parallel_max_logit_delta=float((teacher.float()-z.float()).abs().max()),
            native_parallel_argmax_disagreements=int((teacher.argmax(-1)!=pred).sum()),
            row_nll_sums=losses,window_token_sha=hashlib.sha256(bytes(chunks.contiguous().view(torch.uint8).flatten().tolist())).hexdigest(),
            warmed_median_prefill_ms=median(pre),warmed_median_ttft_ms=median(ttft),
            warmed_steady_decode_tokens_per_second=1000*(a.decode-1)/median(steady),
            persistent_prefill=old,persistent_postdecode=model.cache_stats(fin)))
    return reviews


def main(a):
    if min(a.rows,a.context,a.batch,a.repetitions)<1 or a.decode<2:
        raise ValueError('positive dimensions and at least two decode tokens are required')
    torch.set_num_threads(a.threads)
    d=torch.device(a.device)
    dtype=torch.bfloat16 if a.bf16 else torch.float32
    results=[]
    for p in (a.no_loop,a.loop):
        model,conf,ref=attach(p,d,dtype)
        tokenizer,sha=codec(conf[0],a.tokenizer)
        docs,manifest=dataset(a.held,tokenizer)
        stored=conf[-1]
        if sha!=stored['tokenizer'] or manifest!=stored['held']:
            raise ValueError('tokenizer and held manifest must match the training recipe')
        results.append(dict(ck_meta=conf,refinements=ref,books=score_arm(model,docs,ref,a,d)))
        del model
        gc.collect()
        if d.type=='cuda':torch.cuda.empty_cache()
    x,y=results
    if x['ck_meta']!=y['ck_meta'] or x['refinements']!=0 or y['refinements']<1:
        raise ValueError('require matched no-Loop / trained Loop checkpoint pair')
    for m,n in zip(x['books'],y['books'],strict=True):
        assert m['window_token_sha']==n['window_token_sha']
    print(json.dumps(dict(scope='paired TextC only, not external reference',device=str(d),dtype=str(dtype),
        context=a.context,decode=a.decode,rows=a.rows,arms=results),indent=2,allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--no-loop',type=Path,required=True);p.add_argument('--loop',type=Path,required=True)
    p.add_argument('--held',nargs='+',type=Path,required=True);p.add_argument('--tokenizer',type=Path)
    p.add_argument('--device',default='cuda');p.add_argument('--bf16',action='store_true')
    p.add_argument('--context',type=int,default=256);p.add_argument('--decode',type=int,default=16)
    p.add_argument('--rows',type=int,default=48);p.add_argument('--batch',type=int,default=4)
    p.add_argument('--repetitions',type=int,default=3);p.add_argument('--threads',type=int,default=1)
    main(p.parse_args())
