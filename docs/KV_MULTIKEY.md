# Multikey RecGen readout and slot isolation

## What this checks

The earlier fixed-address experiment succeeded, but its old dual-binding follow-up still changed its answer when an irrelevant slot was replaced. This experiment varies four queried keys in the same context, with random record order, independently sampled values from six classes (duplicates allowed), and a longer held-out delay. Values cannot be inferred from another record, source order, or the query. The backbone is frozen v0.8-B (Alice or Oz); adapters learn the synthetic task from scratch, not natural text.

- **Value-only control:** previous accepted-group write plus last-character V residual, with learned token-query-to-K attention.
- **Address residual:** additionally write the first observed character's normalized embedding into the new K slot. Compare the same learned attention and training conditions to the value-only control.
- **Tied matching:** with the same address write, compare the query embedding with that K subspace directly by cosine similarity at fixed temperature; train the value decoder but not query/key matching. This variant explicitly engineers token-identity matching, rather than demonstrating emergent semantics. No slot index or answer labels enter the reader.

Each completed four-character group causes exactly one RecGen append. Older entries are byte-identical, and the key and value signals do not add cache slots or increase slot width. The query is accepted as the first pending character of a new group, with no cache write. Changing the query reuses the very same committed KV. To change a candidate record value, the code recomputes that one actual append from the original pre-commit state with a different final accepted character, then swaps only that resulting K/V slot while holding all other cached entries and the near state fixed. Removing KV from both reader and original decoder is a negative control.

CPU FP32, 600 optimizer steps, batch 64, three adapter seeds per configuration. Training uses keys a/b/c/d at delays 2 and 6. Held-out settings use delays 6, 16, and 32 with the same key inventory, and an additional delay-16 setting with c/d/e/f (exactly two of four keys, e/f, were absent in adapter training). There are 112 new contexts × four queries = 448 answers per held-out setting. Greedy accuracy is over all 47 characters. No teacher answer is passed to generation. The six answer values and record grammar are shared across training/eval; the unseen-key setting is not an unseen-value or open-vocabulary test.

## Results

Means across three seeds; Alice / Oz are separate frozen bases. At delay 32, all four keys were known from training but the distance was not. In the mixed-key test at delay 16, half of the keys were unseen.

| Reader/write variant | Delay-32 answer accuracy | Delay-32 target slot: original and intervened answers both right | Delay-32 irrelevant slot leaves answer unchanged | Mixed seen/unseen key answer accuracy |
|---|---:|---:|---:|---:|
| Value-only, learned query/key | 80.7% / 66.4% | 68.6% / 45.5% | 94.1% / 87.5% | 62.3% / 57.9% |
| Address residual, learned query/key | 100% / 100% | 100% / 100% | 100% / 100% | 60.8% / 62.5% |
| Address residual, tied token matching | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% |

The last variant also answered correctly after changing the query while retaining the exact same KV, and passed both single-slot interventions on the mixed-key test. Removing KV dropped its accuracy to approximately 10–16% across those settings. The value-only model could often answer correctly without satisfying both interventions. Learned addressing with a stronger stored key solved the trained-address case but did not reliably transfer to unseen addresses. Tied matching deliberately binds both sides to the same existing token embedding; this is evidence for an explicit addressing mechanism, not for generalizing learned attention to new semantics.

The direct address/value residuals and synthetic reader are opt-in. They were not tested on natural-text training or larger pretrained models. They do not justify changing v0.8-B generation, increasing loop depth, or claiming general language retrieval. A next test should remove the fixed field positions or use compositional multi-token keys and independent values.

## Run

Install CPU PyTorch 2.10 as in the main README. From a clean checkout:

```sh
(cd checkpoints && sha256sum -c SHA256SUMS.txt)
python experiments/kv_multikey.py checkpoints/v08-B-7407.pt --load checkpoints/multikey/multikey-tied-alice-k2.pt
python experiments/kv_multikey.py checkpoints/v08-oz-B-7407.pt --load checkpoints/multikey/multikey-tied-oz-k2.pt

# Reproduce trained-attention arms and the tied-matching arm (three seeds each).
python experiments/kv_multikey.py checkpoints/v08-B-7407.pt
python experiments/kv_multikey.py checkpoints/v08-B-7407.pt --key-scales 2 --tied
# Repeat with v08-oz-B-7407.pt.
```

The saved opt-in adapters are seed 1501, chosen in advance. `--load` checks the required base hash and evaluates fresh synthetic records, including all four keys and the mixed seen/unseen setting.

[Experiment code](../experiments/kv_multikey.py) · [Raw results and fresh checks](../results/multikey/) · [Adapters](../checkpoints/multikey/).
