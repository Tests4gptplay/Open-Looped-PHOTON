"""Physical CPU scale pilot, not a language-quality benchmark or GPU replacement."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import statistics
import time

import torch
from torch.nn import functional as F

from train_c_text import TextC, codec, dataset, dump_atomic, held


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    conf = json.loads(a.config.read_text())
    encode, tokenizer_digest = codec(conf, a.tokenizer)
    train, train_hashes = dataset(a.train, encode)
    valid, held_hashes = dataset(a.held, encode)
    assert min(map(len, train + valid)) > a.context
    assert len({x[1] for x in train_hashes + held_hashes}) == len(train_hashes + held_hashes)
    m = TextC(conf)
    n = sum(p.numel() for p in m.parameters())
    assert n == conf['expected_unique_parameters']
    opt = torch.optim.Adafactor(m.parameters(), lr=a.lr, foreach=False)
    sample = torch.Generator().manual_seed(a.seed+43119)
    log = dict(format='text-c-cpu-scale-v1', config=conf, parameters=n,
               seed=a.seed, refinements=a.refinements, threads=a.threads, context=a.context,
               batch=1, optimizer='torch.optim.Adafactor', lr=a.lr, dtype='float32',
               eval_windows_per_book=a.eval_windows, torch_version=str(torch.__version__),
               cpu=os.environ.get('PILOT_CPU', 'unspecified'),
               source=os.environ.get('PILOT_SOURCE', 'unspecified'),
               train=train_hashes, held=held_hashes, tokenizer_sha256=tokenizer_digest, trace=[])
    before = held(m, valid, a.context, a.refinements, 'cpu', count=a.eval_windows)
    log['held_initial'] = before
    print(json.dumps(dict(started=True, parameters=n, held_initial=before)), flush=True)
    m.train()
    p = next(m.parameters()).view(-1)
    initial_probe = p[:4096].detach().clone()
    for j in range(a.steps):
        src = train[j % len(train)]
        pos = int(torch.randint(len(src)-a.context+1, (1,), generator=sample))
        x = src[pos:pos+a.context].unsqueeze(0)
        opt.zero_grad(set_to_none=True)
        t0 = time.monotonic()
        logits = m(x, refinements=a.refinements)
        loss = F.cross_entropy(logits[:, 1:].flatten(0, 1), x[:, 1:].flatten())
        t1 = time.monotonic()
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(m.parameters(), 2., error_if_nonfinite=True)
        t2 = time.monotonic()
        opt.step()
        t3 = time.monotonic()
        row = dict(step=j+1, train_book=j % len(train), start_token=pos,
                   input_sha256=hashlib.sha256(x.numpy().tobytes()).hexdigest(),
                   loss=float(loss.detach()), grad_norm=float(grad),
                   forward_s=t1-t0, backward_and_clip_s=t2-t1, optimizer_s=t3-t2,
                   step_s=t3-t0, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        assert math.isfinite(row['loss'])
        log['trace'].append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
    log['n_updated_probe'] = int(torch.count_nonzero(initial_probe != p[:4096].detach()))
    assert log['n_updated_probe'] > 0
    opt.zero_grad(set_to_none=True)
    log['held_final'] = held(m, valid, a.context, a.refinements, 'cpu', count=a.eval_windows)
    log['supervised_tokens'] = a.steps * (a.context-1)
    log['median_step_s_excluding_first'] = statistics.median(r['step_s'] for r in log['trace'][1:])
    log['peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if a.checkpoint:
        dump_atomic(dict(format=log['format'], step=a.steps, config=conf, model=m.state_dict(),
                         optimizer=opt.state_dict(), sampling_rng=sample.get_state(),
                         torch_rng=torch.get_rng_state(), report=log), a.checkpoint)
    log['peak_rss_kib_after_optional_save'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    a.out.write_text(json.dumps(log, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(complete=True, held_final=log['held_final'],
                          median_step_s=log['median_step_s_excluding_first'],
                          peak_rss_kib=log['peak_rss_kib'])), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('config', 'out', 'tokenizer'):
        p.add_argument('--'+k, required=True, type=Path)
    p.add_argument('--checkpoint', type=Path)
    for k in ('train', 'held'):
        p.add_argument('--'+k, nargs=2, required=True, type=Path)
    p.add_argument('--seed', type=int, default=14017)
    p.add_argument('--refinements', type=int, required=True, choices=(0, 2))
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--steps', type=int, default=20)
    p.add_argument('--context', type=int, default=32)
    p.add_argument('--eval-windows', type=int, default=8)
    p.add_argument('--lr', type=float, default=.002)
    a = p.parse_args()
    if a.steps < 2 or a.context < 8 or a.eval_windows < 1 or a.threads < 1:
        p.error('need at least two steps, context >= 8, and positive thread/eval counts')
    run(a)
