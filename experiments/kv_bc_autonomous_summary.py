"""Apply the precommitted B/C autonomous-recall gate and matched comparisons."""
import argparse
import json
from pathlib import Path
import random
from statistics import mean

from kv_bc_autonomous_curriculum import SEEDS

ARMS = ('B', 'C')


def load(root, stem, arm, seed):
    out = json.loads((root/f'{stem}-{arm}-{seed}.json').read_text())
    assert not out['smoke'] and out['seed'] == seed and out['arm'] == arm
    assert out['contract'] == {'replay_exact': True, 'future_causal': True}
    return out


def rows(result, ident, width):
    return result['panels'][str(ident)][str(width)]


def measures(panel, near):
    select = [i for i, b in enumerate(panel['near']) if b == near]
    correct = [i for i in select if panel['exact'][i]]
    names = ('exact', 'all_edits_and_query', 'query_pair', 'missing_stop', 'decoy_unchanged')
    return {k: mean(panel[k][i] for i in select) for k in names} | {
        'single_field_pairs': [mean(row[i] for i in select) for row in panel['edits']],
        'decoy_retention_given_correct': mean(panel['decoy_unchanged'][i] for i in correct) if correct else None,
    }


def summarize(trained, ident, width):
    out = {}
    for arm in ARMS:
        out[arm] = [{name: measures(rows(result, ident, width), near)
                     for near, name in ((False, 'far'), (True, 'near'))}
                    for result in trained[arm]]
    return out


def bootstrap_diff(samples):
    # Reuse each fixture's per-seed average across the paired draw; seeds are fixed.
    r = random.Random(48411)
    n = len(samples)
    dist = sorted(mean(samples[r.randrange(n)] for _ in range(n)) for _ in range(5000))
    return [dist[125], dist[4874]]


def compare(trained, idn, width, near):
    b, c = ([rows(rep, idn, width) for rep in trained[a]] for a in ARMS)
    mask = [j for j, x in enumerate(b[0]['near']) if x == near]
    assert len({x['fixture_sha256'] for x in b+c}) == 1 and mask
    by_seed = [[q['all_edits_and_query'][j]-p['all_edits_and_query'][j] for j in mask] for p, q in zip(b,c,strict=True)]
    diff = [mean(xs) for xs in zip(*by_seed, strict=True)]
    return dict(C_minus_B=mean(diff), bootstrap95=bootstrap_diff(diff), seeds=[mean(x) for x in by_seed])


def passes(s):
    return (s['all_edits_and_query'] >= .20 and s['missing_stop'] >= .80
            and (s['decoy_retention_given_correct'] or 0) >= .80)


def main(a):
    trained = {arm: [load(a.results, 'dev', arm, s) for s in SEEDS] for arm in ARMS}
    assert len({r['initial_sha'] for rs in trained.values() for r in rs}) == 1
    hashes = []
    for b,c in zip(trained['B'], trained['C'], strict=True):
        assert b['train']['steps'] == c['train']['steps'] == 1200
        for key in ('targets','prompt_chars','ordered_batch_sha256'):
            assert b['train'][key] == c['train'][key]
        hashes.append(b['train']['ordered_batch_sha256'])
    dev = {w: summarize(trained,36,w) for w in (40,64)}
    pass_seeds = {arm: [s for s, d in zip(SEEDS, dev[40][arm], strict=True)
                        if passes(d['near']) and passes(d['far'])] for arm in ARMS}
    gate = any(len(v) >= 2 for v in pass_seeds.values())
    out = dict(dev=dev, gate=gate, gate_passing_seeds=pass_seeds, matched_ordered_batch_sha256=hashes,
               confirm=None, candidate=None)
    if a.confirm:
        assert gate
        confirm = {arm: [load(a.results, 'confirm', arm, s) for s in SEEDS] for arm in ARMS}
        out['confirm'] = {}
        compare40 = []
        for idn in (1400,103):
            item = {w: dict(scores=summarize(confirm,idn,w), near=compare(confirm,idn,w,True),
                            far=compare(confirm,idn,w,False)) for w in (40,64)}
            out['confirm'][idn] = item
            compare40.extend([item[40]['far'], item[40]['near']])
        if len(pass_seeds['C']) >= 2 and all(q['C_minus_B'] >= .10 and q['bootstrap95'][0] > 0
               and all(x > 0 for x in q['seeds']) for q in compare40):
            out['candidate'] = 'C'
        if len(pass_seeds['B']) >= 2 and all(q['C_minus_B'] <= -.10 and q['bootstrap95'][1] < 0
               and all(x < 0 for x in q['seeds']) for q in compare40):
            out['candidate'] = 'B'
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('results', type=Path)
    parser.add_argument('--confirm', action='store_true')
    main(parser.parse_args())
