"""Read-only checkpoint checks: native CPU reload, one unsaved update, Loop token flips."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from train_c_text import TextC, codec, dataset, held


@torch.inference_mode()
def loop_transitions(model, held_inputs, context, count):
    generator = torch.Generator().manual_seed(771039)
    out = {}
    for j, source in enumerate(held_inputs):
        starts = torch.randperm(len(source)-context+1, generator=generator)[:count]
        tokens = source[starts[:, None]+torch.arange(context)[None, :]]
        scores, correct = [[] for _ in range(3)], [[] for _ in range(3)]
        for chunk in tokens.split(4):
            target = chunk[:, 1:].reshape(-1)
            for r in range(3):
                logits = model(chunk, refinements=r)[:, 1:].flatten(0, 1)
                scores[r].append(F.cross_entropy(logits, target, reduction='none'))
                correct[r].append(logits.argmax(-1) == target)
        ok = [torch.cat(arm) for arm in correct]
        nll = [torch.cat(arm) for arm in scores]
        transitions = []
        for r in (1, 2):
            diff = nll[r] - nll[r-1]
            transitions.append(dict(previous=r-1, current=r, mean_nll_delta=float(diff.mean()),
                                    wrong_to_correct=int((~ok[r-1] & ok[r]).sum()),
                                    correct_to_wrong=int((ok[r-1] & ~ok[r]).sum()),
                                    nll_increased=int((diff > 0).sum()), nll_decreased=int((diff < 0).sum())))
        out[j] = dict(scored_tokens=ok[0].numel(), accuracy=[float(x.float().mean()) for x in ok],
                      nll=[float(x.mean()) for x in nll], transitions=transitions)
    return out


def main(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    ck = torch.load(a.checkpoint, weights_only=True, map_location='cpu', mmap=True)
    conf, report = ck['config'], ck['report']
    with torch.device('meta'):
        m = TextC(conf)
    m.load_state_dict(ck['model'], strict=True, assign=True)
    assert sum(p.numel() for p in m.parameters()) == report['parameters']
    # Nonpersistent RoPE buffers, if any, are not in state_dict.
    # TextC constructs the positions during forward.
    assert all(not b.is_meta for b in m.buffers())
    enc, digest = codec(conf, a.tokenizer)
    tr, tr_sha = dataset(a.train, enc)
    te, te_sha = dataset(a.held, enc)
    assert (digest, tr_sha, te_sha) == (report['tokenizer_sha256'], report['train'], report['held'])
    context, r = report['context'], report['refinements']
    replay = held(m, te, context, r, 'cpu', count=report['eval_windows_per_book'])
    assert replay == report['held_final']
    fields = dict(refinements=r, loaded_step=ck['step'], held_exact_replay=True)
    if r == 2:
        m.eval()
        fields['within_checkpoint_loop_transitions'] = loop_transitions(
            m, te, context, report['eval_windows_per_book'])
    opt = torch.optim.Adafactor(m.parameters(), lr=report['lr'], foreach=False)
    opt.load_state_dict(ck['optimizer'])
    g = torch.Generator()
    g.set_state(ck['sampling_rng'])
    torch.set_rng_state(ck['torch_rng'])
    src = tr[ck['step'] % len(tr)]
    pos = int(torch.randint(len(src)-context+1, (1,), generator=g))
    x = src[pos:pos+context].unsqueeze(0)
    m.train()
    logits = m(x, refinements=r)
    loss = F.cross_entropy(logits[:, 1:].flatten(0, 1), x[:, 1:].flatten())
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(m.parameters(), 2., error_if_nonfinite=True)
    opt.step()
    assert math.isfinite(float(loss.detach()))
    fields.update(test_update_step=ck['step']+1, loss=float(loss.detach()), grad_norm=float(grad),
                  input_sha256=hashlib.sha256(x.numpy().tobytes()).hexdigest(), saved_new_checkpoint=False)
    a.out.write_text(json.dumps(fields, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('out', 'checkpoint', 'tokenizer'):
        p.add_argument('--'+k, required=True, type=Path)
    for k in ('train', 'held'):
        p.add_argument('--'+k, nargs=2, required=True, type=Path)
    p.add_argument('--threads', type=int, default=8)
    main(p.parse_args())
