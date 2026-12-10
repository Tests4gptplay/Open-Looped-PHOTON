"""Exploratory diagnosis: donor K/V swaps after the frozen curriculum, not a gate."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from kv_bc_autonomous_curriculum import BASE_FILE, COL, STEPS, carrier_rows, digest, fixtures, load_arm, read
from looped_photon_v05_recgen_cache import KV


def roll(m, state):
    answers = []
    for _ in range(4):
        d = m.predict(state)
        t = d.logits.argmax(2)
        answers.append(t)
        state = m.accept(state, d, t)
    return torch.cat(answers, 1)


def same(a, b):
    return (a == b).all(1)


@torch.inference_mode()
def evaluate(m, book, carrier, width):
    n = 192
    rows = carrier_rows(book, n, width, 15743 + 36*31 + width, carrier)
    x, y, near, _ = fixtures(rows, torch.Generator().manual_seed(581099+36*13+width), 3, True)
    any_pos = torch.arange(width)[None].expand(n,-1)
    # The only digit keys in the prefix are the actual record keys; locate the source AFTER inference.
    marked = x[0][:, :-4] == x[0][:, -2:-1]
    assert marked.sum(1).eq(1).all()
    src = ((any_pos[:, :-4][marked]-1)//4)
    f = [[] for _ in COL]
    ce = []; teacher_per_token = []; live_per_token = []; q_ce_delta = []
    for lo in range(0, n, 32):
        i = slice(lo, lo+32)
        p, gold = x[0][i], y[0][i]
        orig = m.prefill(p)
        a = roll(m, orig)
        z, _ = m.score(p, gold)
        zq, _ = m.score(x[4][i], gold)
        teacher_correct = z.argmax(2) == gold
        live_correct = a == gold
        assert torch.equal(teacher_correct.all(1), live_correct.all(1))
        live_per_token.extend(live_correct.tolist())
        teacher_per_token.extend(teacher_correct.tolist())
        losses = -z.log_softmax(2).gather(2, gold[:,:,None]).squeeze(2)
        ce.extend(losses.tolist())
        q_ce_delta.extend((-zq.log_softmax(2).gather(2, gold[:,:,None]).squeeze(2)-losses).tolist())
        mk = torch.arange(orig.commits)[None,:] - src[i,None]
        choose = (mk >= 0) & (mk < 2)
        for j in range(len(COL)):
            donor = m.prefill(x[j+1][i])
            gy = y[j+1][i]
            whole = roll(m, donor)
            pdelta = (donor.kv.k-orig.kv.k).abs().amax((1,3))
            pdelta = torch.maximum(pdelta,(donor.kv.v-orig.kv.v).abs().amax((1,3)))
            def patched(mask):
                k = torch.where(mask[:,None,:,None], donor.kv.k, orig.kv.k)
                v = torch.where(mask[:,None,:,None], donor.kv.v, orig.kv.v)
                return roll(m, replace(orig, kv=KV(k,v)))
            spans, others, full = patched(choose), patched(~choose), roll(m, replace(orig,kv=donor.kv))
            entry = dict(
                first_source_slot_changed=(pdelta[mk == 0] > 0), second_source_slot_changed=(pdelta[mk == 1] > 0),
                any_other_slot_changed=((pdelta > 0) & ~choose).any(1),
                whole_output_changed=~same(whole,a),
                all_kv_output_changed=~same(full,a), source_kv_output_changed=~same(spans,a),
                other_kv_output_changed=~same(others,a),
                whole_exact_pair=same(a,gold)&same(whole,gy), all_kv_exact_pair=same(a,gold)&same(full,gy),
                source_kv_exact_pair=same(a,gold)&same(spans,gy), other_kv_exact_pair=same(a,gold)&same(others,gy))
            f[j].extend(dict(zip(entry, row, strict=True)) for row in zip(*(v.tolist() for v in entry.values()), strict=True))
    def mean(rows):
        return [sum(t)/len(rows) for t in zip(*rows, strict=True)]
    out={}
    for way in (False, True):
        ix = [i for i,z in enumerate(near.tolist()) if z == way]
        out['near' if way else 'far'] = dict(
            teacher_prefix_per_token_accuracy=mean([teacher_per_token[i] for i in ix]),
            greedy_prefix_per_token_accuracy=mean([live_per_token[i] for i in ix]),
            whole_value_greedy=sum(all(live_per_token[i]) for i in ix)/len(ix),
            gold_prefix_nll=mean([ce[i] for i in ix]),
            changed_query_nll_minus_same_query=mean([q_ce_delta[i] for i in ix]),
            effects_per_field=[{k:sum(field[i][k] for i in ix)/len(ix) for k in field[0]} for field in f])
    return out


def main(a):
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    ck = torch.load(a.checkpoint, weights_only=True, map_location='cpu')
    assert ck['base_sha'] == digest(BASE_FILE.read_bytes()) and ck['steps'] == STEPS
    m = load_arm(ck['arm'])
    m.load_state_dict(ck['state_dict'])
    tr = [read(a.data,idn) for idn in (11,174)]
    text = read(a.data,36)
    print(json.dumps(dict(arm=ck['arm'],seed=ck['seed'],checkpoint_sha=digest(a.checkpoint.read_bytes()),
                          widths={w:evaluate(m,text,tr,w) for w in (40,64)}), indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('data', type=Path)
    parser.add_argument('checkpoint', type=Path)
    main(parser.parse_args())
