"""Matched native B/C curriculum, with genuinely greedy counterfactual evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F

from kv_anchor_suffix_tune import novel
from kv_bc_fixed_loop_continuation import greedy, invariants, prose
from kv_native_stream_readout import VOCAB, alice, encode, windows
from looped_photon_v08_c import BASE_FILE, load_arm

SEEDS = (8441, 8461, 8489)
SHA = {
    11: '01b38ea4c710a84bc18d0bd41271a5a1a92b94e97b2812f4dece97d4a694725e',
    174: '38f36b510417177aa87a6a24c968e3ec63a447b7df36a9c1a7c5a3f2d9e51547',
    36: '8417469e3ab664749f7b36ebb85799075818207b0380b54c27d07d592a44117d',
    1400: '9a637118af8e953e9764ec603d9b0a032883384d465acac2e27966a80cf1c6f8',
    103: '6f608ea2da50caf73245ad2996e4ee3c02ef1aa2152f7fcfe209df9aa39e7512',
}
KEY = encode(['2468'])[0]
VAL = encode(['aeio'])[0]
COL = torch.tensor([3, 5, 6])
DOT = VOCAB.index('.')
SPACE = VOCAB.index(' ')
STEPS = 1200
BATCH = 8


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(root, ident):
    f = root / f'{ident}.txt'
    if ident == 11:
        assert digest(f.read_bytes()) == SHA[ident]
        return alice(f)[0]
    return novel(f, SHA[ident])


def carrier_rows(text, n, width, seed, excluded):
    rows = windows(text, n, width, seed)
    assert len(rows) == len(set(rows)) == n
    assert not any(row in t for row in rows for t in excluded)
    return encode(rows)


def fixtures(x, g, k, panel=False):
    n, w = x.shape
    assert w >= 24 and w % 4 == 0
    r = torch.arange(n)
    early = 4 * torch.randint(1, 3, (n,), generator=g) if w >= 32 else torch.full((n,), 4)
    late = 4 * (w // 4 - (3 if w == 24 else 4) - torch.randint(0, 1 + (w >= 40), (n,), generator=g))
    assert ((early + 8 <= late) & (late + 8 <= w - 4)).all()
    perm = torch.rand(n, 4, generator=g).argsort(1)
    # Holdout strata are exactly balanced; train targets are independently random.
    near = r % 2 == 1 if panel else torch.randint(2, (n,), generator=g).bool()
    source = torch.where(near, late, early)
    foil = torch.where(near, early, late)
    v = torch.randint(4, (n, 3), generator=g)
    other = torch.randint(4, (n, 3), generator=g)
    confusable = torch.rand(n, generator=g) < .5
    if k > 1:
        other[confusable, :k-1] = v[confusable, :k-1]
    collide = (v[:, :k] == other[:, :k]).all(1)
    other[collide, k-1] = (other[collide, k-1] + 1) % 4
    base = x.clone()
    # Prevent ambient markup and duplicate keys without sanitizing the prose control panel.
    base[torch.isin(base, torch.cat((KEY, encode([':;?'])[0])))] = SPACE

    def insert(at, key, value):
        record = encode([':2;a ei ']).expand(n, -1).clone()
        record[:, 1] = KEY[key]
        record[:, COL] = VAL[value]
        # In the short-value curriculum, unscored trailing fields are spaces.
        record[:, COL[k:]] = SPACE
        base[r[:, None], at[:, None] + torch.arange(8)] = record

    insert(source, perm[:, 0], v)
    insert(foil, perm[:, 1], other)
    base[:, -4:] = encode([' ?2?']).expand(n, -1)
    base[:, -2] = KEY[perm[:, 0]]

    def answer(c):
        return torch.cat((VAL[c[:, :k]], torch.full((n, 1), DOT)), 1)

    y = answer(v)
    if not panel:
        absent = torch.rand(n, generator=g) < .125
        base[absent, -2] = KEY[perm[absent, 2]]
        y[absent, 0] = DOT
        y[absent, 1:] = SPACE
        mask = torch.ones_like(y, dtype=torch.bool)
        mask[absent, 1:] = False
        return base, y, mask

    # Query flip asks for the pre-existing other record, with no history changes.
    q = base.clone()
    q[:, -2] = KEY[perm[:, 1]]
    missing = base.clone()
    missing[:, -2] = KEY[perm[:, 2]]
    # Change just one source field at a time, including a commit-boundary character.
    shifts = torch.randint(1, 4, (n, 3), generator=g)
    edits, expected = [], []
    for j in range(k):
        e = base.clone()
        new = v.clone()
        new[:, j] = (v[:, j] + shifts[:, j]) % 4
        e[r, source + COL[j]] = VAL[new[:, j]]
        assert (e != base).sum(1).eq(1).all() and torch.equal(e[:, -8:], base[:, -8:])
        edits.append(e)
        expected.append(answer(new))
    decoy = base.clone()
    decoy[r, foil + COL[k-1]] = VAL[(other[:, k-1] + 1) % 4]
    assert (q != base).sum(1).eq(1).all() and (decoy != base).sum(1).eq(1).all()
    return [base, *edits, q, decoy, missing], [y, *expected, answer(other)], near, confusable


def fit(m, train, seed, smoke):
    generator = torch.Generator().manual_seed(seed)
    m.train().requires_grad_(True)
    opt = torch.optim.AdamW(m.parameters(), lr=.002, weight_decay=.01)
    ds = hashlib.sha256()
    steps = 8 if smoke else STEPS
    trace = []
    targets = prompts = 0
    start = time.monotonic()
    for i in range(steps):
        target_len = 1 if i < 120 else 2 if i < 280 else 3
        mode = 'prose' if i % 8 == 7 else f'coded{target_len}'
        w = 24 if i < 120 else (32 if i < 280 else (32, 40, 48)[(i//8) % 3])
        corpus = train[i % 3 == 0]
        if mode == 'prose':
            w = 24
        extra = 8 if mode == 'prose' else 0
        offset = torch.randint(len(corpus)-w-extra+1, (BATCH,), generator=generator)
        data = corpus[offset[:, None]+torch.arange(w+extra)[None]]
        if mode == 'prose':
            x, y = data[:, :w], data[:, w:]
            mask = torch.ones_like(y, dtype=torch.bool)
        else:
            x, y, mask = fixtures(data, generator, target_len)
        for t in (x, y, mask):
            ds.update(bytes(t.flatten().tolist()))
        targets += int(mask.sum())
        prompts += x.numel()
        logits, _ = m.score(x, y)
        loss = F.cross_entropy(logits[mask], y[mask])
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(m.parameters(), 2., error_if_nonfinite=True)
        opt.step()
        if i == 0 or (i+1)%100 == 0 or i+1 == steps:
            row = [i+1, mode, float(loss.detach()), float(grad)]
            trace.append(row)
            print(row, file=sys.stderr, flush=True)
    return dict(trace=trace, steps=steps, targets=targets, prompt_chars=prompts,
                ordered_batch_sha256=ds.hexdigest(), seconds=time.monotonic()-start)


@torch.inference_mode()
def evaluate(m, book, train, ident, count):
    m.eval()
    out = {}
    for w in (40, 64):
        xx = carrier_rows(book, count, w, 15743 + ident*31+w, train)
        x, y, near, confusable = fixtures(xx, torch.Generator().manual_seed(581099 + ident*13+w), 3, True)
        _, pred = greedy(m, torch.cat(x), 4)
        a, *others = pred.split(count)
        hit = (a == y[0]).all(1)
        edits = [hit & (others[j] == y[j+1]).all(1) for j in range(3)]
        q = hit & (others[3] == y[4]).all(1)
        stable = (a == others[4]).all(1)
        miss = others[5][:, 0] == DOT
        to_text = lambda t: [''.join(VOCAB[i] for i in ids) for ids in t.tolist()]
        out[str(w)] = dict(near=near.tolist(), confusable=confusable.tolist(),
            exact=hit.tolist(), edits=[e.tolist() for e in edits], query_pair=q.tolist(),
            all_edits_and_query=(torch.stack([*edits, q]).all(0)).tolist(),
            decoy_unchanged=stable.tolist(), missing_stop=miss.tolist(),
            fixture_sha256=digest(b''.join(bytes(t.flatten().tolist()) for t in [*x, *y])),
            expected=[to_text(t) for t in y], generated=[to_text(t) for t in pred.split(count)])
    out['prose'] = prose(m, book, count, 729041 + ident)
    return out


def main(a):
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.manual_seed(a.seed)
    torch.use_deterministic_algorithms(True)
    count = 8 if a.smoke else 192
    train_texts = [read(a.data, i) for i in (11, 174)]
    m = load_arm(a.arm)
    assert m.group == 4 and m.depth == 2 and m.reader is None
    init = hashlib.sha256()
    for k, t in m.state_dict().items():
        init.update(k.encode())
        init.update(bytes(t.contiguous().reshape(-1).view(torch.uint8).tolist()))
    trained = None
    if a.replay:
        ck = torch.load(a.replay, map_location='cpu', weights_only=True)
        assert ck['arm'] == a.arm and ck['seed'] == a.seed and ck['base_sha'] == digest(BASE_FILE.read_bytes())
        assert ck['steps'] == STEPS
        m.load_state_dict(ck['state_dict'])
    elif not a.zero:
        trained = fit(m, [encode([t])[0] for t in train_texts], a.seed, a.smoke)
    if a.save:
        assert not a.zero and not a.replay and not a.smoke
        torch.save(dict(arm=a.arm, seed=a.seed, base_sha=digest(BASE_FILE.read_bytes()),
                        steps=STEPS, state_dict=m.state_dict()), a.save)
    ids = (1400, 103) if a.confirm else (36,)
    results = {}
    for ident in ids:
        book = read(a.data, ident)
        results[str(ident)] = evaluate(m, book, train_texts, ident, count)
    print(json.dumps(dict(arm=a.arm, seed=a.seed, depth=m.depth, params=sum(p.numel() for p in m.parameters()),
        initial_sha=init.hexdigest(), train=trained, panels=results,
        contract=invariants(m.eval(), book), torch=str(torch.__version__), smoke=a.smoke), allow_nan=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('data', type=Path)
    p.add_argument('--arm', choices=('B', 'C'), required=True)
    p.add_argument('--seed', default=8441, type=int, choices=SEEDS)
    for key in ('smoke', 'zero', 'confirm'):
        p.add_argument('--'+key, action='store_true')
    for key in ('save', 'replay'):
        p.add_argument('--'+key, type=Path)
    main(p.parse_args())
