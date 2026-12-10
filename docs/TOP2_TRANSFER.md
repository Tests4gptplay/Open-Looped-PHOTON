# Zero-shot Top-2 transfer: not demonstrated

The existing Top-2 improvement is real on its trained input family, but the released readers **do not transfer as-is** to natural queries or unformatted prose. No weights, thresholds or defaults were changed. See the [protocol committed before scoring](TOP2_TRANSFER_PROTOCOL.md).

## Same stored evidence, different question wording

We kept the two distant records, their values, and query key identical. Only the fixed query suffix was exchanged for one of two everyday English requests. The held-out carrier contexts and pair constructor are the same as the locked controlled task, with 64 pairs per phase/book.

| Book / value position | Symbolic pair exact | English gate | English pair exact | Correct query forced | Correct slot forced |
|---|---:|---:|---:|---:|---:|
| Alice / first | 100% | 0% | 0% | 65.62% | 65.62% |
| Alice / last | 100% | 0% | 0% | 6.25% | 6.25% |
| Oz / first | 100% | 0% | 0% | 100.00% | 100.00% |
| Oz / last | 100% | 0% | 0% | 37.50%–42.19% | 37.50%–42.19% |

The last two columns are **post-hoc diagnostic interventions**, not model scores. The unmodified query classifier predicts “no request” for all the English prompts, even though the correct cache slot's learned key tag is correct in every case. Forcing the correct decoded **query key only** restores activation in all cases, but not reliably the answer. Forcing the exact source **slot** as well gives the same paired accuracy (one compatible slot per evaluated request). Thus the English query shift exposes both failure to recognize the request and a further readout/output failure even with correct routing, especially for final-position values. The latter still has the English hidden state and base logits unchanged. A query-format translator by itself is not validated as a sufficient repair.

## Actual novel text: LAMBADA subset

The [published benchmark](https://aclanthology.org/P16-1144/) was constructed to probe broad-context word prediction. We use the pinned OpenAI JSONL variant and a custom fixed 128-passage character-model subset of 2,943 qualifying lines. Target words repeat as whole words within the last 256 characters but not as a whole word in the last 40. In three selected cases the 40-character boundary cuts through a mention; the short suffix can retain a fragment. This is not the standard full benchmark. No full prefix-plus-word is found in either prior book's training chapters. Only IDs and aggregate metrics are distributed. Source: [original release](https://zenodo.org/records/2630551).

| Book / accepted prefix | Gate fires | Reader off CE | Reader on CE | Greedy word exact, either arm |
|---|---:|---:|---:|---:|
| Alice / 256 | 0/128 | 3.220965 | 3.220965 | 0/128 |
| Alice / 40 | 0/128 | 3.220666 | 3.220666 | 0/128 |
| Oz / 256 | 0/128 | 3.164342 | 3.164342 | 0/128 |
| Oz / 40 | 0/128 | 3.164180 | 3.164180 | 0/128 |

The reader remains idle at the first character and across all teacher-forced target steps (726 characters per checkpoint and context length); it changed zero logits. The exact column uses independently generated fixed-gold-length strings, not teacher forcing. Neither the reader-off nor reader-on base performs strongly here. These results cannot show that *active* long-range retrieval is useless on prose: the extra reader did not engage.

## Next decision

Keep this reader opt-in for its verified task. To test genuine transfer, train and ablate both recognition of natural requests and value readout under varied query expressions, while retaining source-only swaps and no-request controls. A pure syntax frontend does not address the residual failure above, and no broader NLP quality claim follows from this pilot.

## Reproduce

Use the repository's pinned `alice.txt` and `oz.txt` files:

```bash
curl -fL https://openaipublic.blob.core.windows.net/gpt-2/data/lambada_test.jsonl -o lambada.jsonl
for b in alice oz; do
  w=checkpoints/v08-B-7407.pt
  [ "$b" != oz ] || w=checkpoints/v08-oz-B-7407.pt
  c="checkpoints/certified-top2/$b-1501.pt"
  python experiments/kv_top2_transfer.py "$b" "$b.txt" "$w" "$c" lambada.jsonl
  python experiments/kv_top2_intent_audit.py "$b" "$b.txt" "$w" "$c" lambada.jsonl
done
```

[Raw measurements and row IDs](../results/top2-transfer/) · [Preregistered protocol](TOP2_TRANSFER_PROTOCOL.md). No defaults changed.
