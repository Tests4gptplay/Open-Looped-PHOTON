"""Score Qwen3-0.6B-Base on the frozen Text C token windows, without remote code."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import torch
from torch.nn.functional import cross_entropy
from tokenizers import Tokenizer

from c_text_corpus_scale import CONTEXT, HELD, digest
from train_c_text import dataset

REPO = 'Qwen/Qwen3-0.6B-Base'
WEIGHT_SHA256 = 'cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba'
REVISION = 'da87bfb608c14b7cf20ba1ce41287e8de496c0cd'

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def next_losses(logits, ids):
    if (logits.shape[:2] != ids.shape) or ids.shape[1] < 2:
        raise ValueError('misaligned model output')
    return cross_entropy(logits[:, :-1].flatten(0, 1).float(),
                         ids[:, 1:].flatten(), reduction='none').reshape(len(ids), -1)

def alignment_check():
    ids=torch.tensor([[3,2,1,0]])
    logits=torch.zeros(1,4,4)
    logits[0,0,2]=logits[0,1,1]=logits[0,2,0]=20
    assert next_losses(logits,ids).max()<1e-6
    assert next_losses(logits.roll(1,1),ids).mean()>1.
    print('next-token alignment checked')

@torch.inference_mode()
def evaluate(data, manifest, model_dir, threads):
    from transformers import Qwen3ForCausalLM

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    m=json.loads(manifest.read_text())
    if m['context']!=CONTEXT or m['held_books']!=list(HELD):
        raise ValueError('unexpected evaluation manifest')
    tok_path=model_dir/'tokenizer.json'
    original=data/'tokenizer.json'
    if sha(original)!=m['tokenizer_sha256']:
        raise ValueError('unpinned Text C tokenizer')
    def encoder(p):
        t=Tokenizer.from_file(str(p))
        return lambda s:t.encode(s,add_special_tokens=False).ids
    paths=[data/f'{n}.txt' for n in HELD]
    q,source=dataset(paths,encoder(tok_path))
    if sha(tok_path)!=m['tokenizer_sha256']:
        c,_=dataset(paths,encoder(original))
        if not all(torch.equal(a,b) for a,b in zip(c,q,strict=True)):
            raise ValueError('tokenizers produce different held-book token IDs')
    for n,ids,h in zip(HELD,q,source,strict=True):
        v=m['books'][str(n)]
        if (h[1],digest(ids),len(ids)) != (v['sha256'],v['token_sha256'],v['tokens']):
            raise ValueError('held-book bytes or token IDs mismatch')
    conf=json.loads((model_dir/'config.json').read_text())
    if (conf['model_type'],conf['hidden_size'],conf['num_hidden_layers'])!=('qwen3',1024,28):
        raise ValueError('unexpected model geometry')
    if sha(model_dir/'model.safetensors')!=WEIGHT_SHA256:
        raise ValueError('official pinned weight SHA-256 mismatch')
    model=Qwen3ForCausalLM.from_pretrained(str(model_dir),local_files_only=True,
        use_safetensors=True,dtype=torch.float32,attn_implementation='sdpa')
    model.eval()
    by_book={}
    for n,tokens in zip(HELD,q,strict=True):
        losses=[]
        hashes=[]
        for r in m['held'][str(n)]:
            x=tokens[r['offset']:r['offset']+CONTEXT]
            k=digest(x)
            if k!=r['input_sha256']:
                raise ValueError('held-window mismatch')
            x=x[None]
            losses.append(float(next_losses(model(input_ids=x,use_cache=False).logits,x).mean()))
            hashes.append(k)
        by_book[str(n)]=dict(window_hashes=hashes,window_nll=losses,mean_nll=mean(losses),
                            scored_tokens=len(losses)*(CONTEXT-1))
    value=mean([v for x in by_book.values() for v in x['window_nll']])
    return dict(format='text-c-qwen-base-v1',model=REPO,revision=REVISION,fp32=True,
        manifest_sha256=sha(manifest),tokenizer_sha256=sha(tok_path),
        weight_sha256=WEIGHT_SHA256, parameters=sum(p.numel() for p in model.parameters()),
        scored_tokens=sum(x['scored_tokens'] for x in by_book.values()),mean_nll=value,
        perplexity=math.exp(value),by_book=by_book)

def compare(teacher, student, manifest, update, reference_manifest=None):
    q=json.loads(teacher.read_text()); c=json.loads(student.read_text())
    assert q['format']=='text-c-qwen-base-v1' and q['model']==REPO and q['revision']==REVISION
    assert c['refinements']==0 and c['manifest_sha256']==sha(manifest)
    if q['manifest_sha256'] != c['manifest_sha256']:
        if reference_manifest is None or sha(reference_manifest) != q['manifest_sha256']:
            raise ValueError('supply the exact manifest used to score the reference')
        old = json.loads(reference_manifest.read_text())
        new = json.loads(manifest.read_text())
        before, after = old.pop('training'), new.pop('training')
        if old != new or len(after) <= len(before) or before != after[:len(before)]:
            raise ValueError('student manifest must append only training windows to reuse reference scores')
    elif reference_manifest is not None and sha(reference_manifest) != q['manifest_sha256']:
        raise ValueError('supplied reference manifest does not match reference score')
    held=json.loads(manifest.read_text())['held']
    updates=c['evaluations'][str(update)]
    assert set(q['by_book'])==set(held)==set(updates['by_book'])
    rows={}
    acc=[]
    for k,qb in q['by_book'].items():
        assert qb['window_hashes']==[w['input_sha256'] for w in held[k]]
        cb=updates['by_book'][k]
        assert cb['scored_tokens']==qb['scored_tokens']
        diffs=[x-y for x,y in zip(cb['window_nll'],qb['window_nll'],strict=True)]
        acc.extend(diffs)
        rows[k]=dict(student_nll=cb['mean_nll'],reference_nll=qb['mean_nll'],
                     student_minus_reference_nll=mean(diffs),ppl_ratio=math.exp(mean(diffs)))
    return dict(updates=update,train_tokens=updates['trained_tokens'],reference=q['model'],
                reference_revision=q['revision'], reference_nll=q['mean_nll'],
                student_nll=q['mean_nll']+mean(acc), student_minus_reference_nll=mean(acc),
                ppl_ratio=math.exp(mean(acc)),by_book=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['test','evaluate','compare'])
    for name in ['data','manifest','model-dir','out','reference','student','reference-manifest']:
        p.add_argument('--'+name,type=Path)
    p.add_argument('--threads',type=int,default=8)
    p.add_argument('--update',type=int,default=1024)
    a=p.parse_args()
    if a.mode=='test':
        alignment_check()
    else:
        fields=(a.data,a.manifest,a.model_dir,a.out) if a.mode=='evaluate' else (a.reference,a.student,a.manifest,a.out)
        if not all(fields):
            p.error('missing input or output path')
        doc=evaluate(a.data,a.manifest,a.model_dir,a.threads) if a.mode=='evaluate' else compare(a.reference,a.student,a.manifest,a.update,a.reference_manifest)
        tmp=a.out.with_suffix('.partial')
        tmp.write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
        tmp.replace(a.out)
