# Dense coarse read, sparse index, and block-detail reread

See the [protocol committed before scoring](COARSE_FINE_INDEX_PROTOCOL.md). This is a controlled retrieval study, not a natural-language benchmark or an inference-speed claim.

## Shared task and storage

Both v0.8-B bases are frozen. Each synthetic context has eight four-token records for four entities, with two queried properties per entity, independent values, and randomized record locations. The query identifies an entity and a property, not a slot. The characters act as symbolic word-like IDs; different layouts are not natural-language paraphrases. Training uses short delay settings 2 and 6 and two layouts. Evaluation uses fresh contexts, with short/familiar, long/familiar, and long/unseen layouts. The two long settings contain **identical entities, logical queries, targets, values, counterfactuals, and slots**; field/query order alone changes. Candidate slot IDs are reserved for measurements and oracle diagnostics, never for training the indexer.

The frozen stream uses the accepted-group blend writer without a fixed tail residual. History is appended exactly once per completed four-token block; older entries are unchanged. The learned coarse arm adds a trainable K/V correction derived from every token in the completed block, in the same slot width. It is a **shadow write over captured committed features**, not deployed back into F2's recurrent memory; the raw detail is retained for the comparisons, so this does not demonstrate a lower overall memory footprint. The fixed-write baseline has fewer trainable parameters. The raw models use frozen token embeddings with a trainable projection conditioned on the whole local block.

## Training and comparisons

- On each base with three seeds, first train the fixed-write reader, learned-write reader, and all-raw reader with the same labels, batch size and 600 answer-training updates. No trainable component consumes a true slot ID during this stage.
- Hold the learned coarse reader fixed, then fit a small indexer for 300 updates using the dense reader's attention distribution as a soft target. No oracle rank or slot labels are used. Sweep Top-1/2/4/8 with the same learned coarse weights.
- Evaluate the separately trained raw reader with all blocks, only index-selected Top-2, and only the correct block. Also evaluate learned coarse with only the correct block. The oracle masks use the evaluation slot ID, not the answer. The oracle comparisons test behavior under forced routing, not ordinary model accuracy.
- Create a paired counterfactual by changing one accepted value and replaying that record from its pre-commit state; substitute only that resulting K/V slot and raw record in inference. Do the same for the other property of the same entity as the irrelevant control. Report full-vocabulary greedy accuracy, index hit rate, and the fraction of examples correct both before and after the target intervention. Cache shape and causal update invariants are asserted during capture. The query is accepted without a new cache write.

The experiment identifies which tested intervention helps. It cannot prove that a representation contains no information, that Top-K will be fast in deployment, or that the apparent improvement transfers to natural text.

## Results

Three-seed average, full-vocabulary greedy accuracy (%), Alice / Oz. Top-2 coverage is the proportion of queries whose actual target slot was selected.

| Variant or diagnostic | Short, familiar | Long, familiar | Same long contexts, unseen layout |
|---|---:|---:|---:|
| Fixed coarse write, dense read | 17.36 / 18.40 | 17.53 / 18.06 | 15.80 / 14.76 |
| Learned coarse overlay, dense read | 21.53 / 36.81 | 22.92 / 30.90 | 18.23 / 16.49 |
| Learned coarse read, index Top-2 | 21.53 / 35.07 | 22.22 / 31.42 | 12.67 / 17.01 |
| Top-2 actual target coverage | 12.50 / 36.11 | 14.24 / 31.77 | 1.74 / 9.20 |
| All-raw read, no oracle slot | 43.92 / 25.00 | 44.44 / 18.92 | 18.23 / 17.19 |
| Correct block only, coarse reader | 33.51 / 60.07 | 40.28 / 59.38 | 25.00 / 16.15 |
| Correct block only, raw reader | 55.73 / 50.35 | 56.08 / 48.44 | 15.97 / 19.62 |
| Index Top-2 blocks, raw reader | 22.22 / 22.74 | 23.44 / 20.83 | 17.71 / 15.80 |

- **There is no strong dense reader to compress or sparsify yet.** In a familiar layout on the long set, a correct-block oracle helps the coarse reader (22.92→40.28% and 30.90→59.38%). A raw oracle helps substantially on Alice, but is worse than the coarse oracle on Oz. The fine and coarse spaces have independently trained readouts; this is not a proof that a particular write irreversibly lost information.
- **The index is not ready:** at long/familiar Top-2 the correct block is absent in about 68–86% of queries, despite the similarly low output accuracy for full dense versus Top-2. Output accuracy alone hides this failure. Both original and target-swapped answers are correct in only 4.17% / 11.11% for dense learned coarse on that split; most predictions are not reliable causal retrieval.
- **Layout is an additional bottleneck, not explained by sparse selection.** On the paired long/unseen set even the correct-block raw oracle is weak. With the preselected seed only, a separate four-way layout probe using the same fresh content across views found: changing just the record layout took the raw oracle from 32.81→6.25% / 37.50→4.69%, while changing just the query took it to 37.50% / 32.03%. This localization is exploratory (one seed per base); it does not assert that all query layouts are harmless.
- A symbolic parser with explicit knowledge of the three vocabulary classes recovers every target on all splits. It is just a **data-integrity positive control**, not a learned model score.

**Next gate:** improve position-robust extraction from observed complete blocks and the dense query-conditioned read. Require correct answers under swaps before training a new sparse index. Do not choose Top-K from these held-out results or modify default generation.

## Reproduce

CPU PyTorch 2.10, from a clean checkout:

```sh
(cd checkpoints && sha256sum -c SHA256SUMS.txt)
python experiments/kv_index_split_audit.py
python experiments/kv_coarse_fine_index.py checkpoints/v08-B-7407.pt --load checkpoints/coarse-fine/index-alice.pt --isolate-layout
python experiments/kv_coarse_fine_index.py checkpoints/v08-oz-B-7407.pt --load checkpoints/coarse-fine/index-oz.pt --isolate-layout
# Full three-seed corpus of results:
python experiments/kv_coarse_fine_index.py checkpoints/v08-B-7407.pt --save index-alice-retrained.pt
python experiments/kv_coarse_fine_index.py checkpoints/v08-oz-B-7407.pt --save index-oz-retrained.pt
```

The saved readout, shadow writer and indexer use prespecified seed 1501. These are not standalone language models. [Raw runs, matched layout probes, and split audit](../results/coarse-fine/).
