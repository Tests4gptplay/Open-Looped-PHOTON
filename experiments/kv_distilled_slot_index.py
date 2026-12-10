"""Train a frozen dense reader, then a separate compact coarse slot index."""
import argparse
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

from kv_answer_pairs import load_base
from kv_coarse_fine_index import dataset
from kv_field_rearrangement import DenseProbe, evaluate, stream_audit, view, views
from kv_multikey import SEEDS


class IndexedReader(nn.Module):
    mode = "set"

    def __init__(self, reader):
        super().__init__()
        self.reader = reader
        self.query = nn.Linear(96, 32)
        self.key = nn.Linear(128, 32)
        self.head_gate = nn.Linear(96, 4)
        self.top_k = 2

    def committed(self, groups):
        with torch.no_grad():
            pool = self.reader.summarize(self.reader.feature(self.reader.emb(groups)))
            _, value = self.reader.kv(pool).chunk(2, -1)
        key = F.normalize(self.key(pool).unflatten(-1, (4, 8)), dim=-1)
        return key.flatten(-2), value

    def from_kv(self, key, value, q, only=None):
        with torch.no_grad():
            pool = self.reader.summarize(self.reader.feature(self.reader.emb(q)))
        query = F.normalize(self.query(pool).unflatten(-1, (4, 8)), dim=-1)
        scores = (query[:, None] * key.unflatten(-1, (4, 8))).sum(-1)
        index = (scores.relu() * F.softplus(self.head_gate(pool))[:, None]).sum(-1) * 8
        if only is None and self.top_k:
            chosen = index.topk(min(index.size(1), self.top_k), dim=1).indices
            only = torch.zeros_like(index, dtype=torch.bool).scatter_(1, chosen, True)
        selected = index if only is None else index.masked_fill(~only, -torch.inf)
        state = (selected.softmax(-1).unsqueeze(-1) * value).sum(1)
        return self.reader.pred(state), index

    def forward(self, groups, q, only=None):
        return self.from_kv(*self.committed(groups), q, only)


@torch.no_grad()
def metrics(model, data, paired=None):
    row = evaluate(model, data, paired)
    x, q, gold, *_ = data
    _, s = model(x, q)
    best = s.topk(2, dim=-1).indices
    idx = torch.arange(len(gold))
    hard = s.masked_fill(F.one_hot(gold, s.size(1)).bool(), -torch.inf).amax(1)
    p = s.softmax(-1)
    row.update(top2=float((best == gold[:, None]).any(-1).float().mean()),
               margin=float((s[idx, gold] - hard).mean()),
               entropy=float(-(p * p.clamp_min(1e-30).log()).sum(-1).mean()))
    return row


def train(reader, model, trainsets, validation, seed, mode, steps, warm):
    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=.0025)
    rng = torch.Generator().manual_seed(seed + (181273 if mode == "teacher" else 99241))
    trace = []
    for j in range(steps):
        x, q, gold, y, *_ = trainsets[j % len(trainsets)]
        rows = torch.randint(len(y), (192,), generator=rng)
        x, q, gold, y = x[rows], q[rows], gold[rows], y[rows]
        if mode == "teacher":
            only = F.one_hot(gold, x.size(1)).bool() if j < warm else None
            logits, s = model(x, q, only)
            aux = F.cross_entropy(s, gold) if only is None else logits.new_zeros(())
            weight = .5
        else:
            model.top_k = None if j < warm else 2
            logits, s = model(x, q)
            if mode == "distilled":
                with torch.no_grad():
                    _, teacher = reader(x, q)
                aux = F.kl_div(s.log_softmax(-1), teacher.softmax(-1), reduction="batchmean")
            else:
                aux = logits.new_zeros(())
            weight = 1.
        ce = F.cross_entropy(logits, y)
        loss = ce + weight * aux
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if j + 1 in {warm, steps} or (j + 1) % 100 == 0:
            trace.append(dict(step=j+1, ce=float(ce.detach()), aux=float(aux.detach()),
                              validation=metrics(model, validation)))
    return trace


def main(a):
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    base, digest = load_base(a.base)
    emb = base.embed.weight.detach()
    if a.load:
        ck = torch.load(a.load, weights_only=True)
        assert ck["base_sha256"] == digest
        model = IndexedReader(DenseProbe(emb, "set").eval().requires_grad_(False)).eval()
        model.load_state_dict(ck["state"], strict=True)
        d = views(128, 43532)
        print(json.dumps(dict(test=metrics(model, d["both"], d["familiar"]),
                              stream=stream_audit(base, model, d["both"])), indent=2))
        return
    trainsets = [view(dataset(640, 5728+t, t, False)) for t in (2, 6)]
    validation = views(128, 77919)["both"]
    test = views(128, 43532)
    runs = []
    for seed in SEEDS[:1] if a.smoke else SEEDS:
        torch.manual_seed(seed)
        reader = DenseProbe(emb, "set").eval()
        trace = train(reader, reader, trainsets, validation, seed, "teacher",
                      2 if a.smoke else 500, 1 if a.smoke else 200)
        gate = metrics(reader, validation)
        passed = gate["answer"] >= .95 and gate["oracle_block_answer"] >= .95 and gate["target_pair"] >= .90 and gate["irrelevant_unchanged"] >= .95
        print(seed, "teacher", passed, gate["answer"], flush=True, file=sys.stderr)
        runs.append(dict(seed=seed, arm="teacher", trace=trace, gate=gate, passed=passed,
                         test={k:metrics(reader, test[k]) for k in ("familiar", "both")}))
        if not passed and not a.smoke:
            continue
        reader.requires_grad_(False)
        for mode in ("answer_only", "distilled"):
            torch.manual_seed(seed + 435)
            model = IndexedReader(reader).eval()
            trace = train(reader, model, trainsets, validation, seed, mode,
                          2 if a.smoke else 800, 1 if a.smoke else 300)
            result = {k:metrics(model,test[k],test["familiar"] if k != "familiar" else None)
                      for k in ("familiar","both")}
            audit = stream_audit(base, model, test["both"])
            runs.append(dict(seed=seed, arm=mode, trace=trace, test=result, stream=audit,
                             index_params=sum(p.numel() for p in model.parameters() if p.requires_grad)))
            print(seed, mode, {k: result["both"][k] for k in ("answer","route","top2","target_pair")}, flush=True, file=sys.stderr)
            if a.save and seed == SEEDS[0] and mode == "distilled" and not a.smoke:
                torch.save(dict(base_sha256=digest, seed=seed, state=model.state_dict()), a.save)
    print(json.dumps(dict(base_sha256=digest, torch_version=torch.__version__, smoke=a.smoke,
                          batch=192, runs=runs), indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("--save", type=Path)
    p.add_argument("--load", type=Path)
    p.add_argument("--smoke", action="store_true")
    main(p.parse_args())
