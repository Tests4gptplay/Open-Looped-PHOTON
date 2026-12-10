# Locate the whole-value Top-2 bottleneck

[Protocol](FULL_VALUE_LOCALIZE_PROTOCOL.md). Results come from the public 43,001-parameter backbone, frozen and shared across both write policies. A visible query identifies the intended key. Each write policy/layout has 96 held carriers, with per-field one-character edits and a separate distractor edit, and three probe seeds.

| Writer / record layout | Exact target two-slot KV identical: field 1 / 2 / 3 | Exact target pair | Learned source pair | Learned full value | Oracle with following third slot | Native hidden only |
|---|---:|---:|---:|---:|---:|---:|
| native / inside | 0.0% / 0.0% / 0.0% | 1.6% | 30.1% | 0.7% | 0.7% | 0.3% |
| native / boundary | 0.0% / 0.0% / 100.0% | 2.8% | 45.0% | 1.5% | 2.2% | 0.3% |
| blend / inside | 0.0% / 0.0% / 0.0% | 98.7% | 100.0% | 98.7% | 93.5% | 0.3% |
| blend / boundary | 0.0% / 0.0% / 0.0% | 99.6% | 100.0% | 99.6% | 97.5% | 0.3% |

“Exact target pair” is three-character exact accuracy with the known address. “Learned source pair” measures actual selection accuracy. “Learned full value” measures the end result without access to the known address. “Oracle with following third slot” is a diagnosis, not a Top-2 claim. The exact-value columns score both the original and edited test prefixes, not the training carrier.

| Writer / record layout | Full-value success on both sides after only target K/V swap: field 1 / 2 / 3 | Know query key | Unrelated edit retained a correct answer |
|---|---:|---:|---:|
| native / inside | 0.0% / 0.0% / 0.0% | 100.0% | 0.0% |
| native / boundary | 0.7% / 0.0% / 0.0% | 100.0% | 1.0% |
| blend / inside | 97.6% / 97.6% / 97.6% | 100.0% | 97.6% |
| blend / boundary | 99.7% / 98.3% / 99.7% | 100.0% | 99.7% |

Three-seed raw output: [native / inside](../results/full-value-localize/native-inside.json), [native / boundary](../results/full-value-localize/native-boundary.json), [blend / inside](../results/full-value-localize/blend-inside.json), [blend / boundary](../results/full-value-localize/blend-boundary.json).

## The first demonstrated break is at write time

With native writes, changing the third field of a boundary record changes **none of its two committed K/V slots in 96/96 pairs**. This is an exact collision, not a thresholded similarity. A separate instant-of-acceptance test branches the identical pre-accept snapshot on two distinct final characters. Both streams preserve every older slot and retain different observed last groups; the native new K/V is identical, whereas the blend K/V differs. The native commit uses the predicted bottleneck produced *before* accepting that character. For field 1, its own group similarly does not change, but the second group can register it. For field 3 the signal only changes subsequent K/V, outside the nominated source pair. Giving a learned probe that following slot yields only 2.2% three-character exact here; later differences do not prove usable recovery.

The native interior layout changes the two-slot representation on all edits, yet exact-address decoding is only 1.6%. That is weak decodability under the fixed probe budget, not a proof of information-theoretic collision. Blend re-encodes the fully observed group at acceptance and performs much better on both layouts. On boundary records the full value rises from 2.8% to 99.6% with the exact slot pair. The explicitly query-conditioned selector reaches 100% on the fixed held inputs with blend, and exact-value-only changes to the final field work on both sides of 99.7% of the pairs, with recipient state and other K/V unchanged. It is therefore not sufficient to grow the old read head; the original pair must first contain a usable value.

This test validates an ordered adjacent-pair diagnostic on controlled records. It does not imply that plain discourse automatically supplies a usable retrieval key, that the historical natural-width experiment would be fixed by the writer alone, or that a default change is justified. The next matched experiment should hold the reader and data fixed, run this writer on natural spans, retain no-read/foil controls, and check whether the information is both present and useful without an oracle address.

## Reproduce

Use the existing released seed-1501 small bundle (only its shared backbone is used), CPU PyTorch 2.10.0, and the original pinned Gutenberg Alice/Oz files. The corrected native-boundary smoke output matched in a clean checkout.

```bash
for writer in native blend; do
  for layout in inside boundary; do
    python experiments/kv_full_value_localize.py alice.txt oz.txt checkpoints/natural-top2-width/natural-top2-16-1501.pt "$writer" "$layout"
  done
done
```
