# Top-2 paraphrase adaptation

The [protocol](TOP2_PARAPHRASE_PROTOCOL.md) was committed before full scoring. The primary panel uses four held English templates, two accepted-record offsets and two book carriers. Each cell below averages 64 counterfactual pairs per template and all three training seeds, except for the deterministic frozen arm. “Pair” means both answers are correct.

| Book / value offset | Arm | Decoded key | Active source | Pair | Target K/V only | Decoy retention | Forced query pair | Forced slot pair |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| alice / first | frozen | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 75.4% | 77.7% |
| alice / first | intent | 74.0% | 74.0% | 54.4% | 54.4% | 66.5% | 75.4% | 77.7% |
| alice / first | joint | 74.0% | 74.0% | 73.6% | 73.6% | 74.0% | 99.6% | 100.0% |
| alice / last | frozen | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 17.6% | 17.6% |
| alice / last | intent | 74.0% | 74.0% | 15.6% | 15.6% | 45.7% | 17.6% | 17.6% |
| alice / last | joint | 74.0% | 74.0% | 72.7% | 72.7% | 74.0% | 97.7% | 100.0% |
| oz / first | frozen | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% |
| oz / first | intent | 65.6% | 65.6% | 65.6% | 65.6% | 65.6% | 100.0% | 100.0% |
| oz / first | joint | 65.6% | 65.6% | 65.6% | 65.6% | 65.6% | 100.0% | 100.0% |
| oz / last | frozen | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 30.1% | 30.5% |
| oz / last | intent | 65.6% | 65.6% | 21.2% | 21.2% | 43.4% | 30.1% | 30.5% |
| oz / last | joint | 65.6% | 65.6% | 65.6% | 65.6% | 65.6% | 100.0% | 100.0% |

## What improved and what still fails

- For block-last values, adapting the readout raises live paired accuracy from **15.6% to 72.7%** on Alice and **21.2% to 65.6%** on Oz, with identical query recognition and active-source rate. Both books reach 100% forced-source pairs at both offsets. The source-only K/V edits track the live pair gains, so this is not merely a better guess from the query.
- The remaining loss is concentrated in the query gate. The two held key-near-end forms score **98.4–100%** after readout training, but “for entry {key}, what was recorded?” scores **53.1–64.1%**, and “at key {key}, name its value.” scores **9.4–31.8%**. These forms differ in wording as well as placement, so the present result does not identify placement alone as the cause. An appropriate next experiment is to cross key placement with wording and clause order, separate request intent from key extraction, and evaluate on new withheld combinations rather than optimizing for these four forms.
- Negative gates and the symbolic regression satisfy the fixed margins in this panel. Ordinary book prose and the pinned out-of-domain continuation subset do not activate the experimental reader. This is evidence for value readout under an explicit memory request, not improved language modeling.

## Fixed gates and false activation

| Book / value offset | Held pair range | Slot-only range | Decoy-retention range | Missing key max | Unrelated question max | After answer max | Plain | Symbolic pair | Result |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| alice / first | 31.8%–100.0% | 31.8%–100.0% | 31.8%–100.0% | 3.1% | 2.1% | 0.0% | 0.0% | 100.0% | fail |
| alice / last | 31.2%–98.4% | 31.2%–98.4% | 31.8%–100.0% | 3.1% | 2.1% | 0.0% | 0.0% | 98.4% | fail |
| oz / first | 9.4%–100.0% | 9.4%–100.0% | 9.4%–100.0% | 4.7% | 1.0% | 0.0% | 0.0% | 100.0% | fail |
| oz / last | 9.4%–100.0% | 9.4%–100.0% | 9.4%–100.0% | 4.7% | 1.0% | 0.0% | 0.0% | 100.0% | fail |

**Overall protocol decision: fail.** Each range brackets the minimum and maximum of the four held template means. False-activation maxima are across applicable held templates, not pooled with positives.

## Untuned prose regression

Seed 1501 joint arm only, same 128 pinned LAMBADA passages and 726 gold characters as the [frozen study](TOP2_TRANSFER.md). The previous reader changed no logits here. This selection is exploratory and does not produce a standard benchmark score.

| Book | Prefix chars | Base CE | Joint CE | Changed gold positions | Base / joint greedy exact |
|---|---:|---:|---:|---:|---:|
| alice | 256 | 3.220965 | 3.220965 | 0/726 | 0.0% / 0.0% |
| alice | 40 | 3.220666 | 3.220666 | 0/726 | 0.0% / 0.0% |
| oz | 256 | 3.164342 | 3.164342 | 0/726 | 0.0% / 0.0% |
| oz | 40 | 3.164180 | 3.164180 | 0/726 | 0.0% / 0.0% |

## Mechanism and limits

An additional 21,797 trainable intent parameters read the last 48 accepted characters via a bounded 384-byte per-row int64 buffer at full length. The 2,783 value/out parameters in the second stage already existed. The intent-only arm and the second-stage arm share exactly the same query and slot classifiers and ranker, and their gate and source-hit metrics are asserted identical on the positives. The second stage adds 400 optimizer steps; this isolates where the improvement occurs rather than comparing compute efficiency. The pretrained base and F2 KV write/read are unchanged, and the CLI default and previously published opt-ins are untouched. No new checkpoint is promoted.

Pair correctness requires both answers after a single target value edit. In the stronger slot-only intervention, the query state and base logits are held fixed and only the exact target K/V payload is replaced by its counterfactual; the metric requires the original answer to be correct and the new one to flip correctly. The unrelated-slot intervention similarly requires a correct original answer and retention after a decoy change. No target IDs, correct query keys, or source coordinates are inputs to the main learned read path. Forced-key/source results are diagnostics. The records are synthetic with four digit keys and two possible single-character values. The carrier is held book prose, and the English wording templates are held out, not the keys, answer alphabet, or record grammar. This is not evidence of open-domain language understanding or an efficient sparse attention implementation.

## Reproduce

Use Python with PyTorch 2.10.0 CPU, the repository checkpoints and [Project Gutenberg Alice](https://www.gutenberg.org/cache/epub/11/pg11.txt), [Project Gutenberg Oz](https://www.gutenberg.org/cache/epub/55/pg55.txt), and the pinned [LAMBADA JSONL](https://openaipublic.blob.core.windows.net/gpt-2/data/lambada_test.jsonl); the runner validates dataset bytes. From the repo root:

```bash
python experiments/kv_top2_paraphrase.py alice alice.txt checkpoints/v08-B-7407.pt checkpoints/certified-top2/alice-1501.pt lambada_test.jsonl
python experiments/kv_top2_paraphrase.py oz oz.txt checkpoints/v08-oz-B-7407.pt checkpoints/certified-top2/oz-1501.pt lambada_test.jsonl
```

[Full Alice metrics](../results/top2-paraphrase/alice.json) · [Full Oz metrics](../results/top2-paraphrase/oz.json). A clean-clone Alice smoke run reproduced the original smoke JSON byte-for-byte. An independent 0/1/3/4/47/48/49/75-character check verified that the accepted window stays causal and unchanged in previous snapshots and that the base logits and existing K/V remain bit-identical with the extra reader disconnected. The full runs also test live prediction, immutable old slots, future-token causality and exact replay.
