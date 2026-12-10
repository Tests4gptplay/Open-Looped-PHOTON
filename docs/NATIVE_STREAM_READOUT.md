# Native-stream KV candidate read on Alice and Oz

## Decision

**The integration is functional, but the learned native Top-2 readout does not clear the promotion bar on either book.** Keep v0.8-B as the default. The fixed first-seed adapters are available for audit, not promoted. This closes the specified experiment with a negative attribution result rather than calling all added capacity a retrieval gain.

The transfer is **candidate selection over native KV**, not the toy grammar parser. Book text supplies only observed character IDs: no fields, hints, labels, synthetic slots, or glossaries. The adapter sits after the native prediction, updates real next-character logits, and inherits the original accepted-write path. The backbone remains frozen.

All active arms use the same adapter shape and dense warm-up, then fork over identical examples and budgets. “Local” only uses the current native hidden state for the additional readout; native F2 still has its ordinary cache access. The two remote controls are dense over eligible groups and Top-2 with misaligned values. None of this replaces native dense F2. See the [locked protocol](NATIVE_STREAM_READOUT_PROTOCOL.md).

## Prediction quality

Lower cross-entropy is better, in nats per character. Three adapter seeds per book; each book uses one frozen base. Held-out chapters follow the original splits; the stream consumes all characters through accept, so these absolute values are not directly comparable to historic bulk-prefill results.

| Book | Accepted prefix | Native | Local | Dense | Top-2 | Shifted Top-2 |
|---|---:|---:|---:|---:|---:|---:|
| Alice | 24 | 2.5106 | 2.4313 | 2.4525 | 2.4582 | 2.4509 |
| Alice | 64 | 2.6012 | 2.5540 | 2.5648 | 2.5642 | 2.5668 |
| Alice | 112 | 2.5127 | 2.4680 | 2.4718 | 2.4777 | 2.4766 |
| Oz | 24 | 2.4934 | 2.4534 | 2.4716 | 2.4512 | 2.4664 |
| Oz | 64 | 2.4500 | 2.4145 | 2.4225 | 2.4163 | 2.4324 |
| Oz | 112 | 2.5640 | 2.5063 | 2.5104 | 2.5096 | 2.5221 |

- **Alice:** Top-2 minus local is +0.0102, minus shuffled-value Top-2 -0.0026, and minus dense -0.0005. Top-2 beats local in 0/3 seeds. Top-2 minus frozen native is -0.0369, which alone does not establish retrieval gain.
- **Oz:** Top-2 minus local is +0.0019, minus shuffled-value Top-2 -0.0161, and minus dense -0.0062. Top-2 beats local in 1/3 seeds. Top-2 minus frozen native is -0.0336, which alone does not establish retrieval gain.
- The accuracy and all secondary-length results are saved alongside CE. Each primary run scores 1,024 characters; only the two pre-existing chapter collections are tested. These are matched adapter budgets, not multiple independent pretrained base models.

## Runtime and cache

- Actual predict/accept passed on both bases: no future-token leakage, immutable partial accepts, exactly one slot per completed group, no stale decision acceptance, byte-identical KV when the same tokens are accepted, exact greedy replay, and live-versus-captured logits within 1.91e-6.
- Each native group retains 128 bytes of FP32 KV; this adapter adds **zero persistent KV bytes**, but it does score eligible keys and add compute. Each active arm has 3263 allocated adapter parameters. The local control leaves the matcher unused; the shifted arm matches the Top-2 retrieval computation.
- **Alice:** 5.29 → 5.51 ms per character (native → Top-2). Swapping a selected V changes residual logits by up to 2.413; swapping an unselected V does not change them.
- **Oz:** 4.92 → 5.35 ms per character (native → Top-2). Swapping a selected V changes residual logits by up to 0.541; swapping an unselected V does not change them.

The first smoke test caught an adapter registration bug: offline scores changed but the runtime silently fell back to base logits. We fixed it before any full training or held-out A/B and added an assertion that the installed adapter actually changes real prediction logits. Matching values in the final replay are an integration check, not just a feature-capture check.

For the selected/unselected value swaps the native hidden/logits and adapter keys are held fixed. This only tests the residual path, not semantic correctness of a chosen group. Natural text has no labeled correct group. Timing is warmed FP32 CPU batch 1 on short repeated accept/predict loops restarted from the same prefix; it is not a production kernel benchmark or a measurement on the user's hardware.

Follow-up: [counterfactual edits to natural remote mentions](REMOTE_MENTION.md).

## Reproduce

With the same pinned Gutenberg editions as the repo's earlier tests:

```bash
curl -fL https://www.gutenberg.org/cache/epub/11/pg11.txt -o alice.txt
curl -fL https://www.gutenberg.org/cache/epub/55/pg55.txt -o oz.txt
python experiments/kv_native_stream_readout.py alice alice.txt checkpoints/v08-B-7407.pt --no-timing
python experiments/kv_native_stream_readout.py oz oz.txt checkpoints/v08-oz-B-7407.pt --no-timing
python experiments/kv_native_stream_readout.py alice alice.txt checkpoints/v08-B-7407.pt --load checkpoints/native-stream-readout/alice-1501.pt
python experiments/kv_native_stream_readout.py oz oz.txt checkpoints/v08-oz-B-7407.pt --load checkpoints/native-stream-readout/oz-1501.pt
```

[Raw scores, contracts and measured timing](../results/native-stream-readout/) · [Fixed first-seed snapshots](../checkpoints/native-stream-readout/).

Protocol SHA-256 before full training and test: `8f7f6297244b57fd39b043bdb3fb65fe89248c51a2cc59306eec0517ddd294ed`.
