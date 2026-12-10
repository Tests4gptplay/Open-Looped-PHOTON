"""Paired native benchmark for the byte-level TextC pilot (not an external comparison)."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import re
from statistics import mean, median
import time

import torch
import torch.nn.functional as F

BOOKS = {
    74: '74d77384b123a6360db9ab58463cff8b38df8525fbdc6000c81ee388e1f3cf10',
    98: 'd54c2b80d40a40b982cd88852c6180bb944d95acdb028af3d0e01a1750681784',
}
NAMES = (b'Nora', b'Lina', b'Kira', b'Tess', b'Mira', b'Evan', b'Liam', b'Theo')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_book(path, expected_sha):
    """Preserve book UTF-8 bytes other than wrapper, BOM and CRLF normalization."""
    raw = path.read_bytes()
    if digest(raw) != expected_sha:
        raise ValueError(f'pinned Gutenberg digest mismatch: {path}')
    body = raw.decode('utf-8-sig').replace('\r\n', '\n')
    start = re.search(r'^\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\n',
                      body, re.IGNORECASE | re.MULTILINE)
    end = list(re.finditer(r'^\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*$',
                           body, re.IGNORECASE | re.MULTILINE))
    if not start or not end or start.end() >= end[-1].start():
        raise ValueError(f'Gutenberg wrapper not found: {path}')
    return body[start.end():end[-1].start()].strip().encode('utf-8')


def windows(data, n, width, seed):
    """Disjoint windows from one deterministic random alignment and order."""
    rng = random.Random(seed)
    starts = list(range(rng.randrange(width), len(data)-width+1, width))
    if len(starts) < n:
        raise ValueError('corpus too short for nonoverlapping windows')
    return [(i, data[i:i+width]) for i in rng.sample(starts, n)]


def batch(parts, device):
    return torch.tensor([list(row) for row in parts], dtype=torch.long, device=device)


def autocast_sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def timed(device, op):
    autocast_sync(device)
    start = time.perf_counter_ns()
    value = op()
    autocast_sync(device)
    return value, (time.perf_counter_ns()-start)/1e6


@torch.inference_mode()
def sequence_metrics(model, book, refine, device, rows, context, seed):
    # Score each held byte exactly once per window. Left context is reset at window edges.
    clips = windows(book, rows, context, seed)
    ids = batch([r for _, r in clips], device)
    losses, correct = [], []
    for x in ids.split(16):
        logits = model.forward(x, refinements=refine)
        ce = F.cross_entropy(logits.flatten(0, 1).float(), x.flatten(), reduction='none')
        losses.extend(ce.reshape_as(x).sum(1).cpu().tolist())
        correct.extend((logits.argmax(-1)==x).sum(1).cpu().tolist())
    if not all(math.isfinite(x) for x in losses):
        raise FloatingPointError('nonfinite held NLL')
    nll = sum(losses)/(rows*context)
    return dict(rows=rows, context=context, target_bytes=rows*context, nll_nats_per_byte=nll,
                bits_per_byte=nll/math.log(2), exact_byte_argmax=sum(correct)/(rows*context),
                independent_bos_windows=True, byte_offsets=[i for i, _ in clips],
                nll_row_sums=losses, correct_byte_counts=correct,
                window_sha256=digest(b''.join(x for _, x in clips)))


def native(model, state, refine, count):
    out, logits = [], []
    for _ in range(count):
        log = model.predict(state, refinements=refine)
        token = log.argmax(-1, keepdim=True)
        state = model.accept(state, token)
        out.append(token)
        logits.append(log)
    return torch.cat(out, 1), torch.stack(logits, 1), state


@torch.inference_mode()
def generation_metrics(model, book, refine, device, rows, context, horizon, seed):
    clips = windows(book, rows, context+horizon, seed)
    x = batch([p[:context] for _, p in clips], device)
    target = batch([p[context:] for _, p in clips], device)
    state = model.prefill(x)
    pred, z, _ = native(model, state, refine, horizon)
    joined = torch.cat((x, pred), 1)
    ref = model.forward(joined, refinements=refine)[:, context:, :]
    fit = pred==target
    return dict(rows=rows, context=context, horizon=horizon, first_byte_accuracy=float(fit[:, 0].float().mean()),
                exact_horizon=float(fit.all(1).float().mean()),
                mean_exact_prefix_bytes=float(fit.long().cumprod(1).sum(1).float().mean()),
                teacher_truth_not_fed=True, max_parallel_vs_native_logit_delta=float((ref-z).abs().max()),
                parallel_vs_native_argmax_differences=int((ref.argmax(-1)!=pred).sum()),
                byte_offsets=[i for i, _ in clips], clip_sha256=digest(b''.join(p for _, p in clips)),
                generated_token_ids=pred.cpu().tolist(), continuations_token_ids=target.cpu().tolist())


@torch.inference_mode()
def timing_metrics(model, book, refine, device, lengths, steps, reps):
    rows = {}
    for n in lengths:
        start = min(12345, len(book)-n)
        block = book[start:start+n]
        x = batch([block], device)
        def first_token(state):
            return model.predict(state, refinements=refine).argmax(-1, keepdim=True)
        def advance(state, count):
            # Do not stack logits or copy outputs in the timing path.
            for _ in range(count):
                state = model.accept(state, first_token(state))
            return state
        # Warm once at this shape, including model kernels and allocation paths.
        advance(model.prefill(x), steps)
        prefill, first, decode, ttft = [], [], [], []
        for _ in range(reps):
            state, prep = timed(device, lambda: model.prefill(x))
            z, just_first = timed(device, lambda: first_token(state))
            before = model.cache_stats(state)
            # Steady state excludes the first prediction and its commitment.
            state = model.accept(state, z)
            if steps>1:
                state, steady = timed(device, lambda: advance(state, steps-1))
            else:
                steady = None
            after = model.cache_stats(state)
            # A separate end-to-end interval avoids double accounting synchronization overhead.
            _, total = timed(device, lambda: first_token(model.prefill(x)))
            prefill.append(prep)
            first.append(just_first)
            decode.append(steady)
            ttft.append(total)
        median_decode = median(decode) if steps>1 else None
        rows[n] = dict(prompt_sha256=digest(block), prompt_bytes=n, generated_tokens=steps, timed_repetitions=reps,
                       prefill_ms=prefill, first_prediction_ms=first, ttft_ms=ttft,
                       steady_decode_ms=decode, median_prefill_ms=median(prefill),
                       median_first_prediction_ms=median(first), median_ttft_ms=median(ttft),
                       median_steady_tokens_per_s=(1000*(steps-1)/median_decode if steps>1 else None),
                       cache_after_prefill=before, cache_after_decode=after)
    return rows


def paired_bootstrap(deltas, seed, draws=2000):
    """Conditional comparison across held windows, not across training seeds."""
    rng = random.Random(seed)
    n = len(deltas)
    sims = sorted(mean(deltas[rng.randrange(n)] for _ in range(n)) for _ in range(draws))
    return [sims[int(.025*draws)], sims[int(.975*draws)-1]]


def memory_cases(book, count, filler_len):
    filler = windows(book, count, filler_len, 118451)
    rows=[]
    for j, (i, s) in enumerate(filler):
        first, edited, foil = (NAMES[(j+k)%len(NAMES)] for k in (0, 3, 5))
        a = b'In the old harbor, the keeper was named '
        marker = b'. The sailor was named '+foil+b'.\n'
        query = b'\nIn the old harbor, the keeper was named '
        left = a+first+marker+s+query
        right = a+edited+marker+s+query
        assert len(left) == len(right) and left[-len(query):] == right[-len(query):]
        rows.append((i, left, right, first+b'.', edited+b'.'))
    return rows


@torch.inference_mode()
def memory_metrics(model, book, refine, device, count):
    pairs=memory_cases(book, count, 128)
    pa=batch([p[1] for p in pairs],device)
    pb=batch([p[2] for p in pairs],device)
    truth_a=batch([p[3] for p in pairs],device)
    truth_b=batch([p[4] for p in pairs],device)
    a=native(model,model.prefill(pa),refine,truth_a.shape[1])[0]
    b=native(model,model.prefill(pb),refine,truth_b.shape[1])[0]
    ca=(a==truth_a).all(1); cb=(b==truth_b).all(1)
    return dict(rows=count, exact_name_and_period_original=float(ca.float().mean()),
                exact_name_and_period_edited=float(cb.float().mean()), paired_exact=float((ca&cb).float().mean()),
                outputs_change_fraction=float((a!=b).any(1).float().mean()),
                selected_address_given=False, descriptive_only=True, filler_byte_offsets=[p[0] for p in pairs],
                prompts_sha256=digest(b''.join(x for p in pairs for x in p[1:3])),
                expected_original=truth_a.cpu().tolist(), expected_edited=truth_b.cpu().tolist(),
                generated_original=a.cpu().tolist(), generated_edited=b.cpu().tolist())


def load(path, device):
    from c_text_llm import TextC
    ck=torch.load(path, map_location='cpu', weights_only=True)
    model=TextC(ck['config']).to(device)
    model.load_state_dict(ck['model'], strict=True)
    return ck,model.eval()


def get_vocab(model, ck):
    c=ck['config']
    return c.get('vocab_size', c.get('vocab', getattr(model,'vocab_size',None)))


def main(a):
    device=torch.device(a.device)
    if min(a.rows,a.context,a.generation_rows,a.decode,a.horizon,a.repetitions,a.threads,*a.lengths)<1 or a.memory_rows<0:
        raise ValueError('positive counts/lengths (or zero optional memory rows) required')
    torch.set_num_threads(a.threads)
    paths=(a.no_loop,a.loop)
    (c0,m0),(c1,m1)=[load(path,device) for path in paths]
    if c0['config']!=c1['config'] or c0['data_sha']!=c1['data_sha'] or c0['step']!=c1['step']:
        raise ValueError('paired benchmark requires identical architecture, corpus and checkpoint step')
    if int(c0['refinements'])!=0 or int(c1['refinements'])<1:
        raise ValueError('supply distinct no-loop and Loop training checkpoints in that order')
    if any(v is not None and v != 257 for v in (get_vocab(m0,c0),get_vocab(m1,c1))):
        raise ValueError('this pilot scores byte-token models only')
    books={k:read_book(a.data/f'{k}.txt',v) for k,v in BOOKS.items()}
    opts=[('trained_no_loop',m0,c0,0,paths[0]),
          ('trained_loop',m1,c1,int(c1['refinements']),paths[1])]
    if a.inference_ablation:
        opts.append(('loop_checkpoint_inference_ablation',m1,c1,0,paths[1]))
    out={'scope':'matched byte-level internal CPU/GPU benchmark; not OpenPHOTON or 0.6B', 'device':str(device),
         'threads':a.threads,'torch':str(torch.__version__),'timing_batch_size':1,
         'timing_excludes_tokenization_transfer_and_output_serialization':True,
         'timing_order':'sequential warmed arms; descriptive timing only',
         'held_book_digests':BOOKS,'arms':{}}
    for name,m,c,ref,p in opts:
        record=dict(checkpoint_sha256=digest(p.read_bytes()), trained_refinements=int(c['refinements']),
                    evaluated_refinements=ref, step=int(c['step']), training_sha256=c['data_sha'],
                    parameters=sum(z.numel() for z in m.parameters()),
                    parameter_dtype=str(next(m.parameters()).dtype), held={})
        for k,v in books.items():
            b=dict(language=sequence_metrics(m,v,ref,device,a.rows,a.context,8731+k),
                   generation=generation_metrics(m,v,ref,device,a.generation_rows,a.context,a.horizon,29513+k))
            if a.memory_rows:
                b['paired_memory']=memory_metrics(m,v,ref,device,a.memory_rows)
            record['held'][k]=b
        record['native_timing']=timing_metrics(m,books[74],ref,device,a.lengths,a.decode,a.repetitions)
        out['arms'][name]=record
    x,y=(out['arms'][k] for k in ('trained_no_loop','trained_loop'))
    out['paired_effects']={}
    for k in books:
        a0=x['held'][k]
        a1=y['held'][k]
        assert a0['language']['window_sha256']==a1['language']['window_sha256']
        assert a0['generation']['clip_sha256']==a1['generation']['clip_sha256']
        deltas = [(new-old)/a.context for old,new in zip(
            a0['language']['nll_row_sums'],a1['language']['nll_row_sums'],strict=True)]
        out['paired_effects'][k]=dict(paired_95pct_window_bootstrap_nats_per_byte=paired_bootstrap(deltas,1129+k),
            bootstrap_scope='conditional on this checkpoint pair, not across training seeds',
            loop_minus_no_loop_nats_per_byte=(
            a1['language']['nll_nats_per_byte']-a0['language']['nll_nats_per_byte']),
            loop_minus_no_loop_bits_per_byte=(a1['language']['bits_per_byte']-a0['language']['bits_per_byte']),
            loop_minus_no_loop_greedy_prefix_bytes=(a1['generation']['mean_exact_prefix_bytes']-
                                                   a0['generation']['mean_exact_prefix_bytes']))
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path,help='folder with pinned Gutenberg 74.txt and 98.txt files')
    p.add_argument('--no-loop',type=Path,required=True)
    p.add_argument('--loop',type=Path,required=True)
    p.add_argument('--device',default='cpu')
    p.add_argument('--rows',type=int,default=64)
    p.add_argument('--context',type=int,default=128)
    p.add_argument('--generation-rows',type=int,default=12)
    p.add_argument('--horizon',type=int,default=8)
    p.add_argument('--lengths',type=int,nargs='+',default=[64,128,256])
    p.add_argument('--decode',type=int,default=12)
    p.add_argument('--repetitions',type=int,default=3)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--memory-rows',type=int,default=0)
    p.add_argument('--inference-ablation',action='store_true')
    main(p.parse_args())
