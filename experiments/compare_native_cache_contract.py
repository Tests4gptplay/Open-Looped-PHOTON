"""Standalone C native replay and persistent KV byte accounting (not a cross-model score)."""
import argparse
import json
from pathlib import Path
from statistics import median
import time

import torch
from kv_bc_matched_reader import VOCAB, backbone, encode


def timing(f, repetitions):
    times=[]
    item=f()
    for _ in range(repetitions):
        t=time.perf_counter()
        f()
        times.append((time.perf_counter()-t)*1000)
    return item,times


def kv_info(s):
    k,v=s.kv.k,s.kv.v
    remain=[s.top,s.fine,s.previous,s.pending]
    return dict(slots=k.shape[2], k_shape=list(k.shape),v_shape=list(v.shape),dtype=str(k.dtype),
        kv_bytes=sum(x.numel()*x.element_size() for x in (k,v)),
        other_stream_tensor_bytes=sum(x.numel()*x.element_size() for x in remain))


@torch.inference_mode()
def profile(prompt,lengths,new,reps):
    torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    m,sha=backbone('C',8441)
    out={}
    sample=prompt
    for n in lengths:
        x=encode([sample[:n]])
        assert x.shape==(1,n) and n%m.group==0
        s,pre=timing(lambda:m.prefill(x),reps)
        def decode():
            state=s; toks=[]; scores=[]
            for _ in range(new):
                d=m.predict(state)
                token=d.logits.argmax(2)
                state=m.accept(state,d,token)
                toks.append(token);scores.append(d.logits)
            return torch.cat(toks,1),torch.cat(scores,1),state
        (y,log,end),dec=timing(decode,reps)
        seen,last=m.score(x,y)
        assert torch.equal(log,seen) and torch.equal(end.kv.k,last.kv.k) and torch.equal(end.kv.v,last.kv.v)
        info=kv_info(s); final=kv_info(end)
        assert info['slots']==n//4 and final['slots']==(n+new)//4
        out[n]=dict(prefill=info,after_decode=final,prefill_ms=pre,decode_ms=dec,
                    median_prefill_ms=median(pre),median_decode_ms_per_character=median(dec)/new,
                    same_path_replay_exact=True)
    return dict(writer_sha=sha,native_only=True,batch_size=1,decode_chars=new,observations=out,
                torch=str(torch.__version__),scope='timings include native tokens only; no external model run')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('prompt',type=Path,help='already normalized prompt using the model alphabet')
    p.add_argument('--lengths',type=int,nargs='+',default=[64,256,512])
    p.add_argument('--decode',type=int,default=32)
    p.add_argument('--repetitions',type=int,default=3)
    a=p.parse_args()
    sample=a.prompt.read_text(encoding='utf-8').removesuffix('\n')
    if min(a.lengths)<4 or any(x%4 for x in a.lengths) or len(sample)<max(a.lengths) or any(c not in VOCAB for c in sample):
        p.error('use vocabulary characters and lengths divisible by four within the prompt')
    if a.decode<1 or a.repetitions<1:
        p.error('positive decode and repetition counts required')
    print(json.dumps(profile(sample,a.lengths,a.decode,a.repetitions),indent=2,allow_nan=False))
