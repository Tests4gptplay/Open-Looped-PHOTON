# Accepted-blend on unmodified natural prose

[Protocol](NATURAL_BLEND_TRANSFER_PROTOCOL.md). Each writer uses the same frozen 43,001-parameter backbone and the same learned 2-adjacent-slot reader weights within each of three seeds. No records, keys or hints were inserted. Whole-word scores come from parallel spelling including EOS, not free-running generation. NLL is lower-is-better.

| Panel | Cases | Native off → live NLL | Blend off → live NLL | Native → blend learned hit rate |
|---|---:|---:|---:|---:|
| alice | 128 | 2.6041 → 2.4109 | 2.6042 → 2.5212 | 9.1% → 19.0% |
| oz | 128 | 2.5173 → 2.3051 | 2.5172 → 2.4501 | 5.5% → 13.3% |
| lambada | 25 | 3.4980 → 4.2986 | 3.4972 → 4.5632 | 2.7% → 5.3% |
| alice_no_repeat | 128 | 3.1795 → 3.4894 | 3.1793 → 3.5761 | n/a |
| oz_no_repeat | 128 | 3.0635 → 3.4562 | 3.0627 → 3.6674 | n/a |

| Positive panel | Native true → blend true slots, same recipient | Blend true vs native true gain [95% paired interval] | Blend true vs blend foil gain [interval] | Whole word exact: native → blend slots | Zero-memory word exact |
|---|---:|---:|---:|---:|---:|
| alice | 2.4579 → 2.1098 | +0.3482 [+0.2003, +0.4858] | +0.9325 [+0.6453, +1.2284] | 31.0% → 39.3% | 24.2% |
| oz | 2.4356 → 1.9682 | +0.4674 [+0.3153, +0.6145] | +1.0976 [+0.7442, +1.4168] | 31.2% → 44.0% | 26.8% |
| lambada | 4.8497 → 4.3106 | +0.5392 [+0.2026, +0.8598] | +0.8482 [+0.4025, +1.3343] | 0.0% → 0.0% | 0.0% |

**Fixed decisions:** writer-only transfer passes; learned gated branch fails (native) and fails (blend). A positive difference in the transplant table favors newer write information; a positive true-vs-foil difference means the correct source better predicts the outcome.

Intervals resample observed prefixes and first average over the three seeded model heads. The held test does not provide an observable record identifier, unlike the earlier controlled test; an exact earlier occurrence is an offline lexical clue, not a proof of necessary context.

Raw per-row losses, accuracy and activation: [1501](../results/natural-blend-transfer/seed-1501.json), [1517](../results/natural-blend-transfer/seed-1517.json), [1531](../results/natural-blend-transfer/seed-1531.json). [Row IDs and aggregate controls](../results/natural-blend-transfer/summary.json).

## What transferred

- **The write signal transfers to real text.** Transplant only the labeled replacement pair from blend into the native recipient. The query representation, original next-character base logits, output head and positions all remain identical. On both books the blend payload improves next-character NLL and whole-word exactness while beating the blend foil with the same recipient. The readout is exploiting a difference in the stored slots, not a generally better native forward pass. With the reader off the two policies have almost identical NLL in this panel.
- **The writer still does not make autonomous retrieval reliable.** On the blend branch the learned route hits only 19.0% / 13.3% on the two book positive panels. A gate opens on 27.6% / 36.5% of the lexical no-repeat controls. NLL on those controls rises by 0.397 / 0.605 nats, failing the limit. The learned native reader actually scores better than the learned blend reader on these selected positive books despite worse write-only diagnostics. Do not collapse these into one claim.
- **The 25-case lexical LAMBADA control is narrow, not a benchmark score.** Forced blend payload reduces first-character NLL relative to forced native, but both get zero whole words and the live blend branch is worse than no extra reader. These observations do not demonstrate natural free-generation capability.

Keep accepted-blend as the experimental writer. The next mechanism test should improve address identification and when to abstain, with readout weights and writer held fixed, before changing the default. A useful guard must beat no-read on positives **and** preserve normal prediction when extra evidence is absent. The present tests do not assess physical KV I/O performance.

## Reproduce

Run the included script with PyTorch 2.10.0 CPU, the existing archived small bundle (only its frozen 43,001-parameter base is used), [Gutenberg Alice](https://www.gutenberg.org/cache/epub/11/pg11.txt), [Gutenberg Oz](https://www.gutenberg.org/cache/epub/55/pg55.txt), and the pinned [LAMBADA JSONL](https://openaipublic.blob.core.windows.net/gpt-2/data/lambada_test.jsonl). The smoke output matched byte-for-byte in a clean checkout.

```bash
mkdir -p /tmp/natural-blend-cache
model=checkpoints/natural-top2-width/natural-top2-16-1501.pt
for writer in native blend; do
  python experiments/kv_natural_blend_transfer.py alice.txt oz.txt lambada_test.jsonl "$model" /tmp/natural-blend-cache --capture "$writer"
done
python experiments/kv_natural_blend_transfer.py alice.txt oz.txt lambada_test.jsonl "$model" /tmp/natural-blend-cache
```
