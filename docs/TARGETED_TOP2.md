# Targeted training of the original Top-2: failure record

**Do not expose this version in generation.** The existing Top-2 did learn causal retrieval on held-out artificial records carried by real prose, but its missing-key gate failed in all six book/seed runs. The failures and weights are preserved rather than replaced when a follow-up is evaluated.

We kept the projected Q/K, two-candidate weighted V read, and additive output path of the earlier book-trained Top-2, starting from its published seed-1501 checkpoint per base. The repaired accepted-blend writer and backbone are frozen. The new reader trains on source rank, answer from the known source, answer from the actual Top-2, and a need gate from observed context and strongest slot score. Prefix and K/V are obtained from actual predict/accept, never from future labels. Training provides answer/source labels; inference receives neither.

| Book / value position | Old Top-2 pairs | Targeted pairs | Target-only swap pairs | Raw slot recall | Missing-key activated | Unrelated unchanged and correct |
|---|---:|---:|---:|---:|---:|---:|
| Alice / first | 0.00% | 70.31% | 70.31% | 96.88% | 32.73% | 84.64% |
| Alice / last | 0.00% | 93.49% | 93.49% | 98.18% | 39.76% | 96.09% |
| Oz / first | 0.00% | 93.75% | 93.75% | 99.61% | 38.37% | 94.53% |
| Oz / last | 0.00% | 74.74% | 74.74% | 98.96% | 44.01% | 85.16% |

- Holding other slots, observed input and native logits fixed, a paired substitution of the source alters the answer: the paired target-only test follows the paired incoming value where the reader succeeds. Replacing the repaired source with the old writer's source reduced original answer accuracy to roughly 11–18%. This is evidence for a working causal read path in a controlled family, not a language-quality gain.
- The largest failure is **absence detection**. Missing-key cases activate the reader on 32.73–44.01% of held cases (book/phase means), despite strong raw source ranking on present cases. An ordinal high score is not a reliable identity match. Some clean phases also fail the accuracy gate, and acceptance suppression contributes. Both ordinary-prose and post-answer negative sets had zero activation; this does not justify using the model on missing keys.
- The next experiment addresses the identified failure with two independently decoded identities (observed query key and stored slot key), refusing an extra read when no identity agrees. The original Top-2 selection remains inside the set of agreeing slots. See the separately preregistered [follow-up protocol](CERTIFIED_TOP2_PROTOCOL.md).

Follow-up result: [learned key agreement with a separate opt-in reader](CERTIFIED_TOP2.md).

## Reproduce

Use the pinned Gutenberg files `alice.txt` and `oz.txt`.

```bash
python experiments/kv_targeted_top2.py alice alice.txt checkpoints/v08-B-7407.pt checkpoints/native-stream-readout/alice-1501.pt
python experiments/kv_targeted_top2.py oz oz.txt checkpoints/v08-oz-B-7407.pt checkpoints/native-stream-readout/oz-1501.pt
```

[Original protocol](TARGETED_TOP2_PROTOCOL.md) · [All raw results and failure gates](../results/targeted-top2/) · [Fixed-seed diagnostic checkpoints](../checkpoints/targeted-top2/). Default generation is unchanged.
