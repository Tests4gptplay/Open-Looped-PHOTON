# Bigger Top-2 readout, same two slots

[Preregistered protocol](TOP2_WIDTH_PROTOCOL.md). Both optional readers use the same 43,001-parameter frozen base. Their additional trainable parameters are **15,872** and **80,480**. Each trained on the same 400 batches of naturally occurring first-character continuations from Alice. The training side has 1024 positive and 1024 lexical no-repeat examples. Output covers the original alphabet; the observed training positive targets cover 23 different first characters. The 43,001-parameter training token sequence matches the archived 2× backbone run.

| Held panel | Cases | Base NLL | Small live | Wide live | Small always Top-2 | Wide always Top-2 | Small → wide live accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| alice | 159 | 2.9554 | 2.6103 | 2.7529 | 2.7830 | 3.1844 | 28.7% → 25.6% |
| oz | 184 | 3.1227 | 3.2101 | 3.3089 | 3.3208 | 3.5953 | 17.2% → 15.4% |
| lambada | 118 | 3.4043 | 3.9517 | 4.3160 | 4.2667 | 4.8865 | 5.6% → 5.1% |
| alice_no_repeat | 256 | 3.2344 | 3.3071 | 3.4586 | 3.5562 | 3.9834 | 13.0% → 12.9% |
| oz_no_repeat | 256 | 3.1815 | 3.2817 | 3.4364 | 3.5776 | 4.0104 | 13.2% → 11.7% |

NLL is in nats, lower is better. Figures are means over three reader seeds.

| Held panel | Wider minus small: live NLL by seed | Wider live gain vs off | Small → wide Top-2 source hit | Small → wide gate activation | Small → wide true-vs-foil gain |
|---|---:|---:|---:|---:|---:|
| alice | +0.0255 / +0.2599 / +0.1424 | +0.2026 | 7.3% → 5.9% | 47.4% → 49.1% | +0.0718 → +0.1297 |
| oz | +0.1376 / +0.0142 / +0.1446 | -0.1862 | 4.7% → 4.0% | 48.9% → 53.8% | +0.0338 → +0.0213 |
| lambada | +0.3474 / +0.4410 / +0.3049 | -0.9117 | 4.8% → 2.8% | 60.7% → 63.8% | +0.0902 → +0.1569 |
| alice_no_repeat | +0.1149 / +0.2154 / +0.1240 | -0.2241 | n/a | 36.2% → 39.7% | n/a |
| oz_no_repeat | +0.2314 / +0.0724 / +0.1603 | -0.2550 | n/a | 44.8% → 50.0% | n/a |

**Prespecified width-advancement decision: fail.**

Detailed rates and paired bootstrap intervals: [summary](../results/top2-width/summary.json). Per-item first-character losses by seed: [1501](../results/top2-width/seed-1501-per-row.json), [1517](../results/top2-width/seed-1517-per-row.json), [1531](../results/top2-width/seed-1531-per-row.json).
## What width did, and did not, fix

- The wider reader fits the positive training set better: live NLL falls from **2.216 to 1.990**, and exact-slot hit rises from **14.9% to 22.3%** there. But it loses to the smaller reader on every seed in Alice, Oz and the lexical LAMBADA panel. This training/held gap is consistent with overfitting at this budget; it does not show a universal size ceiling.
- On held Alice and Oz, larger width lowers exact-source selection from **7.3% to 5.9%** and **4.7% to 4.0%**. On the held no-repeat controls the widened gate is active in **39.7%** and **50.0%** of prefixes, and mean NLL is **0.224 / 0.255 nats worse** than the unmodified base. The no-repeat samples are just lexical controls, not proof that every activation is wrong.
- Fixing the routing by supplying the exact slot is not enough for the wider reader: it can outperform the nearby foil while still losing to no extra read. Compared to the unmodified base, the wide forced-source NLL is **0.107**, **0.436** and **1.276** nats worse on held Alice, Oz and lexical LAMBADA. In other words, the reader is sensitive to the slot, but does not turn that sensitivity into useful prediction. The separately measured learned route therefore is not the only bottleneck.
- Keep the widened architecture and checkpoint as an experimental branch of the research, not a new default. For a follow-up, keep both widths and change supervision: use multi-source corpus training, pair each correct source with a near-position foil in the answer loss, and penalize modification where lexical evidence is absent. Require both true-vs-foil and true-vs-off gains on entirely held source data before promoting anything. The present result cannot predict general performance at more tokens, alternative losses, or substantially larger scales.

## Reproduce or run the experimental checkpoint

PyTorch 2.10.0 CPU, the pinned [LAMBADA JSONL](https://openaipublic.blob.core.windows.net/gpt-2/data/lambada_test.jsonl), [Gutenberg Alice](https://www.gutenberg.org/cache/epub/11/pg11.txt) and [Gutenberg Oz](https://www.gutenberg.org/cache/epub/55/pg55.txt):

```bash
python experiments/kv_top2_width.py alice.txt oz.txt lambada.jsonl --export /tmp/natural-top2-width
```

The experiment archives [small seed 1501](../checkpoints/natural-top2-width/natural-top2-16-1501.pt) and [wide seed 1501](../checkpoints/natural-top2-width/natural-top2-64-1501.pt) checkpoints. These include the shared base and can be executed independently of the corpora. Neither replaces the normal character-model checkpoint. For the wider one:

```bash
PYTHONPATH=experiments python - <<'PY'
import torch
from generate import normal
from kv_native_stream_readout import VOCAB, encode
from kv_top2_width import load_export
torch.set_num_threads(1)
torch.backends.mha.set_fastpath_enabled(False)
m=load_export("checkpoints/natural-top2-width/natural-top2-64-1501.pt")
prompt=normal("Alice thought about what she saw in the garden. ",VOCAB)
tokens,_,_,_=m.generate(encode([prompt]),32)
print("".join(VOCAB[j] for j in tokens[0].tolist()))
PY
```

Every seed passed live logits matching, exact greedy replay and future-token causality checks; the added reader leaves the originally committed cache unchanged on a fixed accepted prefix. Both archived bundles passed exact reload. The complete smoke run was reproduced byte-for-byte in a clean clone. This is a character-level study, not an evaluation of reasoning, coherent whole-word generation, or KV I/O throughput.

[Follow-up audit of both released readers and the slot handoff](TOP2_WIDTH_AUDIT.md).
