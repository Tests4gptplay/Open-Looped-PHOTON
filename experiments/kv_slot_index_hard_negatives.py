"""Matched hard-negative stress test of the published dense-to-sparse index."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch

from kv_answer_pairs import load_base
from kv_coarse_fine_index import dataset, E, R, L, V, FILL
from kv_distilled_slot_index import IndexedReader, metrics, train
from kv_field_rearrangement import DenseProbe, view, views
from kv_multikey import SEEDS


FAMILIES = ("mixed", "entity", "property", "easy")
BUDGETS = (4, 12, 24)


def perturb(data, family, count):
    x, q, gold, y, alt, pos = data
    gen = torch.Generator().manual_seed(111025)
    e = q[torch.isin(q, E)]
    r = q[torch.isin(q, R)]
    assert e.shape == r.shape == gold.shape
    row = torch.arange(len(q))[:, None]
    # Exactly the same suffix positions, links, values and alternative field draws in each family.
    suffix = torch.rand(len(q), 24, generator=gen).argsort(1) + 14
    assert x.shape[1] == 38 and torch.isin(x[:, 14:], FILL).all()
    e_draw = torch.randint(len(E)-1, (len(q), 24), generator=gen)
    r_draw = torch.randint(len(R)-1, (len(q), 24), generator=gen)
    ek = (E == e[:, None]).long().argmax(1, keepdim=True)
    rk = (R == r[:, None]).long().argmax(1, keepdim=True)
    er = E[e_draw+(e_draw >= ek)]
    rr = R[r_draw+(r_draw >= rk)]
    link = L[torch.randint(len(L), (len(q), 24), generator=gen)]
    value = V[torch.randint(len(V), (len(q), 24), generator=gen)]
    order = torch.arange(24)[None, :]
    same_e = (order % 2 == 0) if family == "mixed" else family == "entity"
    same_r = (order % 2 == 1) if family == "mixed" else family == "property"
    e2 = torch.where(torch.as_tensor(same_e), e[:, None], er)
    r2 = torch.where(torch.as_tensor(same_r), r[:, None], rr)
    # Third held-out record template: [property, value, link, entity].
    decoy = torch.stack((r2, value, link, e2), -1)
    out = x.clone()
    out[row, suffix[:, :count]] = decoy[:, :count]
    assert torch.equal(out[:, :14], x[:, :14])
    assert torch.all((out != x).any(-1).sum(-1) == count)
    em = (out == e[:, None, None]).any(-1)
    rm = (out == r[:, None, None]).any(-1)
    assert torch.all((em & rm).sum(-1) == 1)
    assert torch.all((em & rm)[row[:, 0], gold])
    exp_e = count//2 if family == "mixed" else count if family == "entity" else 0
    exp_r = count//2 if family == "mixed" else count if family == "property" else 0
    assert torch.all(em[:,14:].sum(-1)==exp_e) and torch.all(rm[:,14:].sum(-1)==exp_r)
    return out, q, gold, y, alt, pos


@torch.no_grad()
def score(model, data):
    stats = metrics(model, data)
    x, q, gold, y, alt, pos = data
    ans, logits = model(x, q)
    target = x.clone()
    target[torch.arange(len(y)), gold, pos] = alt
    t_ans, t_logits = model(target, q)
    def hit(scores, k):
        return (scores.topk(k, dim=1).indices == gold[:,None]).any(-1)
    right = ans.argmax(-1) == y
    h2 = hit(logits, 2)
    flags = dict(answer=right, top1=hit(logits, 1), top2=h2,
                 target_pair=right & (t_ans.argmax(-1) == alt),
                 target_swap_top1=hit(t_logits, 1),
                 target_swap_top2=hit(t_logits, 2))
    for k in ("target_swap_top1","target_swap_top2"):
        stats[k] = float(flags[k].float().mean())
    stats["answer_given_hit2"] = float(right[h2].float().mean()) if h2.any() else None
    stats["answer_without_hit2"] = float(right[~h2].float().mean()) if (~h2).any() else None
    assert abs(float(flags["target_pair"].float().mean())-stats["target_pair"]) < 1e-7
    return stats, flags

def reproduction(current, prior):
    # Discrete metrics must match. Return continuous numeric drift separately.
    continuous = {"margin", "entropy", "logit_max_delta_vs_familiar"}
    assert current.keys() == prior.keys()
    mismatches = {k:(prior[k],current[k]) for k in current if k not in continuous and prior[k] != current[k]}
    if mismatches:
        raise AssertionError(f"Discrete standard-test mismatch: {mismatches}")
    return {k:abs(current[k]-prior[k]) for k in current if k in continuous}


def run(a):
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    base, digest = load_base(a.base)
    prior = json.loads(a.prior.read_text())
    assert prior["base_sha256"] == digest
    emb = base.embed.weight.detach()
    trainsets = [view(dataset(640,5728+t,t,False)) for t in (2,6)]
    valid = views(128,77919)["both"]
    standard = views(128,43532)
    fresh = views(256,677941)["both"]
    def canonical(rows):
        x, q, *_ = rows
        return {tuple(a)+tuple(b) for a,b in zip(x[:,:14].sort(-1).values.flatten(1).tolist(),
                                                  q.sort(-1).values.tolist())}
    fresh_keys = canonical(fresh)
    old_keys = set().union(*(canonical(d) for d in (*trainsets, valid, standard["both"])))
    overlap = len(fresh_keys & old_keys)
    assert not overlap and len(fresh_keys) == len(fresh[0])
    subsets = {"clean":fresh}
    for fam in FAMILIES:
        for n in BUDGETS:
            subsets[f"{fam}-{n}"] = perturb(fresh, fam, n)
    out = []
    for seed in SEEDS[:1] if a.smoke else SEEDS:
        torch.manual_seed(seed)
        teacher = DenseProbe(emb,"set").eval()
        train(teacher, teacher, trainsets, valid, seed, "teacher",
              2 if a.smoke else 500, 1 if a.smoke else 200)
        expected = {r["arm"]:r for r in prior["runs"] if r["seed"] == seed}
        drift = {}
        if not a.smoke:
            drift["teacher_gate"] = reproduction(metrics(teacher,valid), expected["teacher"]["gate"])
            assert expected["teacher"]["passed"]
        teacher.requires_grad_(False)
        scores, indicators = {}, {}
        for arm in ("answer_only","distilled"):
            torch.manual_seed(seed+435)
            model = IndexedReader(teacher).eval()
            train(teacher, model, trainsets, valid, seed, arm,
                  2 if a.smoke else 800, 1 if a.smoke else 300)
            if not a.smoke:
                drift[arm] = reproduction(metrics(model,standard["both"],standard["familiar"]), expected[arm]["test"]["both"])
            scores[arm], indicators[arm] = {}, {}
            for case, data in subsets.items():
                scores[arm][case], indicators[arm][case] = score(model, data)
            m=scores[arm]["mixed-24"]
            print(seed,arm,{k:m[k] for k in ("answer","route","top2","target_pair","margin")},file=sys.stderr,flush=True)
        pair = {}
        for case in subsets:
            old, new = (indicators[arm][case] for arm in ("answer_only","distilled"))
            pair[case] = {k:dict(both=int((old[k] & new[k]).sum()),
                                 neither=int((~old[k] & ~new[k]).sum()),
                                 answer_only=int((old[k] & ~new[k]).sum()),
                                 distilled=int((~old[k] & new[k]).sum())) for k in old}
        out.append(dict(seed=seed, scores=scores, paired=pair, reproduced_standard=not a.smoke, continuous_reproduction_delta=drift))
    print(json.dumps(dict(runs=out, base_sha256=digest, prior_sha256=hashlib.sha256(a.prior.read_bytes()).hexdigest(),
                          torch_version=torch.__version__, smoke=a.smoke, canonical_overlap=overlap, queries_per_case=len(fresh[0])),indent=2,allow_nan=False))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("prior",type=Path)
    p.add_argument("--smoke",action="store_true")
    run(p.parse_args())
