# Can paired answers teach routing without slot labels?

[Protocol fixed before scoring](ANSWER_PAIRS_PROTOCOL.md). This follows the [field-rearrangement experiment](FIELD_REARRANGEMENT.md), which separated layout invariance from learning to retrieve. The architecture, FP32, and dense all-slot attention stay fixed. The controlled reader remains a shadow-memory experiment, outside v0.8-B's normal F2 readout.

## Matched conditions

Each frozen base uses three reader seeds, 800 AdamW updates, and 192 answer-bearing examples per update. A training example is a query over eight shuffled synthetic records with two properties per entity. Training uses familiar layouts and short delays; the held-out test uses 128 fresh long contexts, two queries per context and a matched rearranged version of the same records. Both eval layouts use exactly the same targets. Full-vocabulary greedy accuracy is reported.

| Arm | Seen each update | Supervision |
|---|---|---|
| IID CE | 192 independent original examples sampled from the same pool | Answer CE |
| Triplet CE | 64 triples: original, target evidence changed, unrelated evidence changed | Answer CE on the exact same edited examples used by the paired arm |
| Paired objective | Same 64 triples and indices, same order and initialization as Triplet CE | Answer CE + 0.5× log-odds margin for original/target edit + 0.25× Jensen–Shannon consistency for original/irrelevant edit |

Each edit changes exactly one observed token in one record. The target edit changes the correct answer; the unrelated edit changes the other property of the same entity and keeps the correct answer. The generator needs record identity to construct this data but discards it before returning training tensors. There are **no target slot IDs, attention labels, or oracle masks in the training loss**. This is intervention-level supervision with known answer labels, not passive raw-text pretraining. The eval report uses target identity only to score routing, carry out surgical interventions and run the named correct-block oracle control. All normal inference and testing across edits use the same full dense model.

The main comparison for the objective is **Paired vs Triplet CE**, because both train on precisely the same triplets. IID CE controls the number of answer-bearing examples and model updates; it does not control perturbation diversity.

## Results

Held-out joint field/query rearrangement at long delay. Three seeds per base; results are not averaged over new corpora.

| Training arm | Alice answer | Oz answer | Alice both original and target-swap correct | Oz both original and target-swap correct |
|---|---:|---:|---:|---:|
| IID CE | 76.95% | 46.09% | 69.92% | 33.46% |
| Matched Triplet CE | 21.88% | 24.09% | 3.52% | 2.86% |
| Paired objective | 77.60% | 50.65% | 70.96% | 37.89% |

The paired objective improved strongly over CE on identical edited examples, but it did **not** lead to a repeatable win over IID CE. On both bases combined, IID CE and the paired objective each had exactly three seeds (out of six) that passed all 256 original and target-swap cases. The successful seeds were not always the same. Paired-objective answer accuracy by seed (1501 / 1517 / 1531) was Alice **100.00 / 100.00 / 32.81%**, Oz **30.08 / 21.88 / 100.00%**. The other three paired runs are genuine failures, not discarded outliers.

On the unsuccessful paired seeds, giving the correct block raised answer accuracy from **32.81→75.78%**, **30.08→70.31%**, and **21.88→58.98%**. The model can read a fair amount of information if routed correctly, but the oracle is not perfect and does not identify the training cause. Removing KV dropped the paired arm to 15.23% / 15.49%. Invariance is still structural; it does not imply correctness. See the raw files for correct-and-unchanged irrelevant controls, routes, and familiar layout numbers.

**Decision:** Paired answers can train retrieval without slot labels in this synthetic task, but the tested recipe is not a dependable replacement for explicit routing supervision and does not justify Top-K. A useful follow-up would compare a staged dense reader warm-up or better query/data coverage with plain IID CE, matched to the same budget and more seeds, before changing architecture. No changes to default generation or conclusions about natural-language learning.

## Reproduce and audit

CPU PyTorch 2.10 from a clean checkout:

```sh
(cd checkpoints && sha256sum -c SHA256SUMS.txt)
python experiments/kv_answer_pairs_audit.py
python experiments/kv_answer_pairs.py checkpoints/v08-B-7407.pt --load checkpoints/answer-pairs/paired-alice.pt
python experiments/kv_answer_pairs.py checkpoints/v08-oz-B-7407.pt --load checkpoints/answer-pairs/paired-oz.pt
# Full three-arm training:
python experiments/kv_answer_pairs.py checkpoints/v08-B-7407.pt
python experiments/kv_answer_pairs.py checkpoints/v08-oz-B-7407.pt
```

[Raw runs, audit and fresh-load checks](../results/answer-pairs/). The adapters are seed 1501, chosen in advance. Alice's saved run passes, Oz's does not; both are published. Loader verifies the expected base hash.
