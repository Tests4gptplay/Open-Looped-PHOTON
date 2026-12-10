# Slot addressing under context-dependent field roles

The [hard-negative test](SLOT_INDEX_HARD_NEGATIVES.md) kept entity and property vocabularies disjoint. This follow-up removes that shortcut: one nine-symbol alphabet supplies the entity, property, and value fields. An explicit three-marker header tells the model which field is stored in each physical position. Entity/property lookup remains an ordered pair in the query.

## What is actually tested

Each test context appears twice with **exactly the same records and query**. Only the entity/property markers in the header change places. The records contain both ordered keys, and the two answers always differ. Correct behavior means switching to the other record and giving the other answer, not just producing a new token. The training split has four field permutations; the test reserves the two permutations placing the value in the third physical slot. Marker identities are not new. Each context has 16 records.

The reader uses a position-shared marker classifier and soft field assignment. It compares entity with entity and property with property, then reads the parsed value. The header parser uses labeled roles, and the dense teacher uses training slot labels. The independent Top-2 indexers share the frozen parser and reader; only one of them learns an additional KL term from dense scores. Neither gets a gold slot at inference.

## Held-out results

| Arm | Top-1 | Top-2 | Answer | Both schemas correct | Wrong header vs original | Wrong header vs opposite | No header | Target-value pair | Other slot unchanged |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| teacher | 100.00% | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% | 15.59% | 100.00% | 100.00% |
| answer_only | 99.80% | 100.00% | 99.80% | 99.61% | 0.03% | 99.80% | 16.70% | 99.67% | 100.00% |
| distilled | 100.00% | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% | 16.89% | 100.00% | 100.00% |

- The correct-header parser was 100% across all six seeds/base combinations. On 3,072 query-run predictions per student arm, ordinary answer errors were 6 without KL and 0 with KL. Target-substitution pair errors were 10 and 0, respectively. Top-2 contains the target at the rates shown above. A small observed difference on a shared set of contexts is not evidence of broad robustness.
- The paired no-header success rate was zero in every run. Both published fixed-seed checkpoints reproduced the held-out metrics on reload. The canonicalized split audit found zero overlap between train, validation and test contexts.


A swapped header is a valid instruction for the *opposite* task. Scoring it against the original answer should fail if the model uses contextual roles. A missing header yields a uniform field-pooling ablation, not an independently trained role-induction model. More importantly, the paired inputs become identical once the header is removed. No deterministic predictor can answer both members correctly, or exceed 50% per-query accuracy for these pairs without another cue.

## Scope and handoff

This demonstrates compositional use of an explicit schema on a learned slot sidecar, not discovery of arbitrary semantics from text. The model knows that the query is ordered and the schema has three fields. The next useful step is to replace the explicit header with examples or other cues that identify the schema. Compare one and two demonstrations with shuffled or contradictory cues, and retain ambiguous no-cue pairs as a negative control. Do not claim native RecGen integration, language-model competence, or throughput improvements.

Follow-up: [infer the schema from labeled demonstrations](DEMONSTRATION_SCHEMA.md).

## Reproduce

```bash
python experiments/kv_schema_role_swap.py checkpoints/v08-B-7407.pt --save alice-1501.pt
python experiments/kv_schema_role_swap.py checkpoints/v08-oz-B-7407.pt --save oz-1501.pt
python experiments/kv_schema_role_swap.py checkpoints/v08-B-7407.pt --load checkpoints/schema-swap/alice-1501.pt
python experiments/kv_schema_role_swap.py checkpoints/v08-oz-B-7407.pt --load checkpoints/schema-swap/oz-1501.pt
(cd checkpoints && sha256sum -c SHA256SUMS.txt)
```

[Locked protocol](SLOT_SCHEMA_SWAP_PROTOCOL.md) · [Per-seed runs and split audit](../results/schema-swap/) · [Fixed-seed checkpoints](../checkpoints/schema-swap/)

Protocol SHA-256 before training: `6aa15de0bf93ded186dab158f0a11713f03ccbf4bdcd33d4f75959641e4c2f2d`.
