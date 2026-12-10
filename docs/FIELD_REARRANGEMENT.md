# Dense reading under field rearrangement

[Protocol committed before scoring](FIELD_REARRANGEMENT_PROTOCOL.md). This study tests the specific layout failure in the [coarse/fine diagnostic](COARSE_FINE_INDEX.md). No sparse index is trained, and neither the default writer nor the default LM is changed.

## Controlled architecture and data

The two matched coarse probes use the same frozen v0.8-B token embeddings (Alice or Oz), shared token feature extractor, same-width K/V (16 components each), readout, seed schedule and number of trainable parameters. They differ in the aggregation of the input token features. The order-sensitive probe flattens the feature sequence; the set probe concatenates sum, max and min (plus sum of squares for four-token records), with the same output dimensions. Both attend over every committed block. A separately trained fine reader retains four token-level entries per block, using a permutation-invariant block summary as local context; no memory comparison is implied.

These are **shadow-memory probes derived from actual completed records**. The controlled reader uses its new K/V, not v0.8-B's native projected KV or base logits. During the actual-accept audit, shadow entries are computed only after the normal RecGen commit and never fed back into F2; the query creates no new slot, and previously stored slots remain unchanged. Keeping both memories would incur additional storage; no deployment efficiency or natural-text result is claimed.

We reuse the previous synthetic relation grammar with disjoint entity, property and value token inventories. Shared entities have two independently drawn property values. Training uses two layouts, delay settings 2 and 6, batch 64, 800 updates, and the same answer CE plus 0.5× slot-classification CE for every main arm. The correct slot is a **training label**, not a runtime input; the explicitly named oracle mask is a separate diagnostic. There are 112 fresh long-delay contexts with two queries each (224 answers), shared across familiar, record-only, query-only, and simultaneous rearrangements. Targets, token multisets, and slot locations are asserted unchanged between views. Evaluation takes greedy argmax over 47 symbols. Target/irrelevant checks substitute only the chosen shadow slot. Three seeds are used on each frozen base; no best-seed selection. A supplementary preselected-seed experiment removes the slot CE entirely; it is not part of the main matched arm.

## Guard against overclaiming

A bag of token features is allowed here because the synthetic task does not encode order-sensitive semantic roles with the same token inventory. The audit deliberately swaps two ordered key tokens without changing the multiset and measures that the invariant encoding cannot distinguish them. Thus a successful result is evidence for this structured task, **not** a prescription to discard all word order in a language model.

## Results

Three-seed mean full-vocabulary answer accuracy, Alice / Oz. The simultaneous shift holds record identity and query meaning fixed and changes only their arrangement.

| Dense reader / writer | Familiar | Record-only shift | Query-only shift | Both shift |
|---|---:|---:|---:|---:|
| Order-sensitive, one coarse slot | 100% / 100% | 22.02% / 19.79% | 34.82% / 40.03% | 18.75% / 18.30% |
| Set features, one coarse slot | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% |
| Fine-token reader with pooled local context | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% |

With both shifts, the set-feature and fine readers also scored 100% on original-plus-target-counterfactual correctness, irrelevant-slot invariance, and the oracle-block read. The flat reader scored only 0.30% / 0.30% on joint target-pair correctness and 18.01% / 17.56% even with the correct block. This distinguishes layout-sensitive reading from selection among other blocks. The real stream audit reproduced shadow batch predictions with a maximum logit discrepancy below 0.00001 and showed zero K/V difference for the unordered coarse key-reversal collision. The fine reader keeps separate rows, so rows themselves permute; the prediction in this task is unchanged.

**Important negative control:** With the same invariant coarse architecture but answer loss alone, the preselected seed reached only **19.20% / 39.29%** accurately retrieving shifted inputs, despite perfectly matching its own familiar-layout outputs. Both-original-and-target-swap correctness fell to **1.34% / 16.07%**. This single-seed diagnostic is not a statement about impossibility or a general limit of answer-only training. It shows that invariance stabilizes an answer, not that it teaches the model to find the right record. The main success depended on a useful synthetic routing label under this training setup.

**Next gate:** replace hard slot labels with weaker training signals (for example, paired answer supervision with changed versus unchanged evidence) and keep the order-sensitive key path for cases where order carries meaning. Retest both before introducing a sparse index. Do not replace default generation.

## Reproduce

CPU PyTorch 2.10. From a clean checkout:

```sh
(cd checkpoints && sha256sum -c SHA256SUMS.txt)
python experiments/kv_field_rearrangement.py checkpoints/v08-B-7407.pt --load checkpoints/field-layout/layout-alice.pt
python experiments/kv_field_rearrangement.py checkpoints/v08-oz-B-7407.pt --load checkpoints/field-layout/layout-oz.pt
# Full three-mode paired study, and supplementary answer-only control:
python experiments/kv_field_rearrangement.py checkpoints/v08-B-7407.pt
python experiments/kv_field_rearrangement.py checkpoints/v08-B-7407.pt --answer-only
# Repeat with v08-oz-B-7407.pt.
```

[Raw runs, negative control, and fresh-load tests](../results/field-layout/). The two checkpoint adapters are the preselected seed 1501, not standalone models. Loader checks the base checkpoint hash.
