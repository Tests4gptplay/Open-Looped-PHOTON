# Hard-negative stress test for the slot index

The [previous experiment](DISTILLED_SLOT_INDEX.md) found that distillation increased the target slot's score margin, but both arms already had perfect accuracy. This study asks whether the additional margin reduces actual misrouting.

## Setup

We retrained both original indexers for all three seeds on each character-model base with unchanged schedules and required exact reproduction of the original discrete test metrics and logged continuous numeric drift before interpreting the stress test. Neither student was trained on these decoys. The test has 512 queries from 256 fresh synthetic contexts, each with 38 slots. There was no exact train/validation/prior-test overlap after canonicalizing field order and ignoring the filler suffix.

The extra records replace suffix fillers but do not change any original record, query, or answer. A hard decoy shares the query's entity or property, never both. A matched easy decoy has neither. Duplicate **wrong** keys are deliberate so that the target faces many confusable records; exact query matches remain unique. Each model sees identical records. See the [locked protocol](SLOT_INDEX_HARD_NEGATIVES_PROTOCOL.md).

## Results

| Decoy family and count | Top-1 | Top-2 | Answer | Target pair |
|---|---:|---:|---:|---:|
| | Answer-only → distilled | Answer-only → distilled | Answer-only → distilled | Answer-only → distilled |
| clean | 100.00% → 100.00% | 100.00% → 100.00% | 100.00% → 100.00% | 100.00% → 100.00% |
| mixed-4 | 100.00% → 100.00% | 100.00% → 100.00% | 100.00% → 100.00% | 100.00% → 100.00% |
| mixed-12 | 100.00% → 100.00% | 100.00% → 100.00% | 100.00% → 100.00% | 100.00% → 100.00% |
| mixed-24 | 100.00% → 100.00% | 100.00% → 100.00% | 100.00% → 100.00% | 100.00% → 100.00% |
| entity-4 | 100.00% → 100.00% | 100.00% → 100.00% | 100.00% → 100.00% | 100.00% → 100.00% |
| entity-12 | 100.00% → 100.00% | 100.00% → 100.00% | 100.00% → 100.00% | 100.00% → 100.00% |
| entity-24 | 100.00% → 100.00% | 100.00% → 100.00% | 100.00% → 100.00% | 100.00% → 100.00% |
| property-4 | 100.00% → 100.00% | 100.00% → 100.00% | 100.00% → 100.00% | 100.00% → 100.00% |
| property-12 | 100.00% → 100.00% | 100.00% → 100.00% | 100.00% → 100.00% | 100.00% → 100.00% |
| property-24 | 100.00% → 100.00% | 100.00% → 100.00% | 100.00% → 100.00% | 100.00% → 100.00% |
| easy-4 | 100.00% → 100.00% | 100.00% → 100.00% | 100.00% → 100.00% | 100.00% → 100.00% |
| easy-12 | 100.00% → 100.00% | 100.00% → 100.00% | 100.00% → 100.00% | 100.00% → 100.00% |
| easy-24 | 100.00% → 100.00% | 100.00% → 100.00% | 100.00% → 100.00% | 100.00% → 100.00% |

- **Primary case (24 mixed hard decoys):** Top-1 100.00% → 100.00% and mean target-minus-hardest score gap 3.475 → 5.441. The distilled index alone chose the correct slot on 0 paired predictions; the answer-only index alone did so on 0 (3,072 paired predictions overall, clustered by context and seed).
- The test adds many slots, but it does not hide field types: entity, property, link, and value still come from disjoint token sets. Repeating partial matches need not increase the difficulty of identifying a unique exact match. The useful next test is not simply more of the same decoy: make the same token change field roles across contexts and test on held-out role assignments with both arms receiving the same explicit schema, then test whether they can infer roles without one.
- The teacher's discrete validation gate and both students' discrete standard-test metrics reproduced. Maximum absolute numeric drift on the replays: margin 0.647, entropy 0.0526, logit_max_delta_vs_familiar 4.77e-06. These are logged rather than conflated with discrete outcome agreement.

The same contexts are used across seeds; summed paired outcomes are descriptive, not independent statistical observations. This test keeps the original typed vocabulary and tests denser confusable records, not unseen role semantics, longer native context, or runtime performance. No architecture defaults or weights changed.

Follow-up: [swap field roles on identical inputs](SLOT_SCHEMA_SWAP.md).

## Reproduce

From the repository root with CPU PyTorch 2.10:

```bash
python experiments/kv_slot_index_hard_negatives.py checkpoints/v08-B-7407.pt results/distilled-slot-index/alice.json
python experiments/kv_slot_index_hard_negatives.py checkpoints/v08-oz-B-7407.pt results/distilled-slot-index/oz.json
```

[Full per-seed scores, paired counts, and summaries](../results/slot-index-hard-negatives/)

Protocol SHA-256 before running: `3a8ab238796b651dcb5646051190a333b5aad79f8079bc9edcf056388f5a6e20`.
