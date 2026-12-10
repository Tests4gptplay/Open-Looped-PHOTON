# RecGen KV repair: older-task regressions and matched retraining

## Binding tasks

Two distinct tests are needed. The exact historical v0.7 single/double-binding scripts **bulk prefill all target records**, so they do not exercise the changed RecGen write before the answer. First replay the originals (same samples, seeds, and 300/200 AdamW steps). Next keep the same tasks, labels, held-out distractor split, optimizer, and budgets but stream the entire prompt from empty. This puts both data records through RecGen in **all three** matched arms. Do not compare the streaming variants to the bulk-prefill numbers as if preprocessing were identical.

- Native streaming v0.7: original G1 decoder and writer.
- Repaired write: accept-derived local C1/F1 blend plus a same-slot V residual, no extra parameters or slots. The old task puts the value at the **first** position of each record, not at the block tail; therefore the tail residual cannot be credited with directly storing that value.
- Repaired + reader: same write, a newly trained task adapter, and full-model optimization using the same number of steps and batches. This has more parameters and FLOPs, so the comparison is architectural, not compute-matched. The previous fixed-address task reader is **not** reused.

All scored answers are truly generated (greedy over all tokens, 3 outputs). Tests include original and swapped values, a suffix extended by 16 distractor tokens, and two interventions: replace only the queried slot using a counterfactual in which the queried original record changed, or replace only the non-target slot using a separate counterfactual in which the other record changed. Recipient fine state, near context and other slots are held fixed. Note that downstream slots can contain copies from earlier writes; one-slot substitution is a deliberately strong diagnostic, not a necessary condition for all legitimate uses of KV. “Original exact and counterfactual value right” measures correct behavior in both conditions, not merely any response change. One seed per historical binding task.

## Book retraining

Re-run the original v0.8-B book recipe with three paired seeds (7407/7417/7433), 400 optimizer steps, batch 12, 13 observed/8 scored characters, original splits, batch sampler and hashes. Both arms train from the same initial weights. Compare native write with repaired write (blend + same-slot V residual). No retrieval-specific reader is attached to either arm. CPU FP32; original depth=2. Keep the original character bridge, prefill path, loss and clip settings. The historical bridge-isolation check compares native KV, so the wrapper temporarily disables the candidate write only for that isolated check; the later causal/replay contract uses the real candidate. These are short-window language tests, not a benchmark of long-range language tasks.

## Natural-text outcome: no replicated benefit

| Book (trained from scratch) | Native CE | Repaired-write CE | Native accuracy | Repaired-write accuracy |
|---|---:|---:|---:|---:|
| Alice | 2.57611 | 2.58307 | 27.44% | 27.56% |
| Oz | 2.45468 | 2.45876 | 30.18% | 30.01% |

CE is nats/character (lower is better). Across the three paired seeds, the changes were +0.02403 / -0.00435 / +0.00121 on Alice and +0.00607 / +0.00112 / +0.00506 on Oz. This is small and not evidence of improvement, despite the short frozen-weights regression previously passing. Free continuations remain fragmentary under both writers. Reported accuracy and CE need not move together. Per-phase metrics, true greedy samples, batch hashes, and 6 native plus 6 repaired run logs are in the raw JSON.

## Binding outcome: recovery on the fixed key, incomplete selection of two keys

Exact three-token answers in the original hold-out:

| Route | Single, exact | Single, +16 distractors | Double, exact | Double, +16 distractors | Both queries right per double context |
|---|---:|---:|---:|---:|---:|
| Legacy bulk prefill | 68/89 | Not measured | 50/94 | Not measured | 10/47 |
| Native streaming | 20/89 | 20/89 | 28/94 | 26/94 | 0/47 |
| Repaired write, streaming | 67/89 | 47/89 | 25/94 | 26/94 | 0/47 |
| Repaired write + new reader, streaming | 89/89 | 89/89 | 66/94 | 59/94 | 19/47 |

The exact historical after-training evaluator output matched the archived JSON on both tasks. All six unmodified book runs also reproduced their archived final metrics, samples, training traces, initial weight hashes and batch hashes exactly.

For single-binding with the reader, replacing only the target KV slot changed all 89 answer values to the new correct value, and replacing the non-target slot changed none. In double binding, 38/94 original answers were exact and changed to the correct new value on a target-only swap. On a non-target swap, the answer value changed in 33/94 attempts; only 55/94 originally exact answers stayed correct. That is an improvement over native streaming but not reliable two-key routing. These old tasks have fixed positional keys and a single training seed each; this is not arbitrary or unseen-key retrieval. The extended distractor run is a new streaming stress test, not a historical repro number.

**Decision:** Keep default v0.8-B. The direct writer rescues much of the fixed-key streaming regression, and a new reader passes its one-key controls, but two-key isolation and natural-text benefit did not meet the promotion bar. Next train and test independent multi-key values and penalize wrong-slot dependence with explicit paired query/target swaps, while checking that non-target replacements do not change the selected answer. Do not add loop depth or change KV dtype before that.

## Reproduce from the repository root

Use Python 3.12 and CPU PyTorch 2.10.0 (see the [main README](../README.md)). The scripts below train from scratch. The checkpoints for these runs are not bundled in this update; supply `--checkpoint PATH` to save a run locally.

```bash
mkdir -p reproduced/kv-regression
for task in single double; do
  for mode in legacy native write reader; do
    python experiments/kv_binding_regression.py "$task" "$mode" > "reproduced/kv-regression/bind-$task-$mode.json"
  done
done

curl -fL https://www.gutenberg.org/cache/epub/11/pg11.txt -o alice-pg11.txt
curl -fL https://www.gutenberg.org/cache/epub/55/pg55.txt -o oz-pg55.txt
for book in alice oz; do
  case "$book" in alice) text=alice-pg11.txt ;; oz) text=oz-pg55.txt ;; esac
  for seed in 7407 7417 7433; do
    python experiments/kv_retrain_books.py "$book" "$text" --seed "$seed" > "reproduced/kv-regression/book-$book-native-$seed.json"
    python experiments/kv_retrain_books.py "$book" "$text" --seed "$seed" --write > "reproduced/kv-regression/book-$book-write-$seed.json"
  done
done
(cd reproduced/kv-regression && python ../../experiments/regression_summary.py)
```

[Summary with counts and phase deltas](../results/kv-regression/kv-regression-summary.json) · [Raw runs](../results/kv-regression/).
