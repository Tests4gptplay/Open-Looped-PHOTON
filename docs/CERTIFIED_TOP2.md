# Opt-in Top-2 with learned key agreement

**All six runs cleared the locked controlled-task gates.** Keep native defaults unchanged. The [missing-key failure](TARGETED_TOP2.md) and its checkpoints remain a distinct negative result.

## Change

Reuse the initial book-trained Top-2 query/key/value projections and output layer. The repaired writer is still accepted-blend. Add two classifiers: the key requested by the observed suffix (or none), and the key represented by each committed K/V group (or background). Read only if the decoded keys agree. Use the original scores and weighted mixture of up to two compatible values; a single match is never padded with an unrelated value. There is no raw-record lookup, oracle location or new per-slot metadata at inference. The evidence used to label the grammar is available only during training.

The first stage learns ranking, source readout and identities, the second stage trains the actual compatible-candidate read. The frozen base and initial reader weights stay the same. Fresh window sampler seeds are used for the follow-up, with the same chapter holdouts and locked gates; this is not a new independent corpus. Exact 128-character carrier overlap between evaluations is 2 windows for Alice and 0 for Oz (128 windows per book); inserted records use a new seed. Neither holdout enters training.

## Tests

| Book / value position | Old Top-2 pairs | New both correct | Source slot selected | Target swap pairs | Missing-key activation |
|---|---:|---:|---:|---:|---:|
| Alice / first | 0.00% | 99.48% | 100.00% | 99.48% | 3.65% |
| Alice / last | 0.00% | 99.48% | 100.00% | 99.48% | 3.65% |
| Oz / first | 0.00% | 98.96% | 100.00% | 98.96% | 3.39% |
| Oz / last | 0.00% | 100.00% | 100.00% | 100.00% | 3.39% |

- Replacing one source slot with the opposite repaired value makes the predicted answer switch. Replacing the source with its native-written counterpart reduces original correctness to 0.52–1.04% (book/phase means). This perturbation can affect both gate and value. On an unrelated-only edit, 99.48–100% keep the original correct answer.
- No unmodified held-out prose or post-answer activates the extra read. Ordinary next-character cross-entropy equals the same accepted-blend base with the reader off. This is non-regression, not natural-text improvement.
- **Missing-key false activation remains:** 3.39–3.65% in the means above, under the preregistered 5% per-run gate. Some groups are still misclassified. Conflicting duplicate keys, unfamiliar key alphabets, and arbitrary language cues are not resolved by this test. Learned agreement is not proof of identity.
- The gate controls output, not storage traffic: it still scans eligible K/V before choosing values, and the native dense attention still runs. This is not a storage I/O or runtime speedup claim.
- Live predict/accept and the generation CLI were checked. The CLI rejects the failed V1 weights, a reader trained for a different base, or a reader without accepted-blend.

Follow-up: [zero-shot natural-question and natural-prose validation](TOP2_TRANSFER.md) did not show transfer.

## Use

```bash
python experiments/generate.py checkpoints/v08-B-7407.pt "your prompt" --recgen-write accepted-blend --recgen-reader checkpoints/certified-top2/alice-1501.pt
```

For the Oz B checkpoint, use `checkpoints/certified-top2/oz-1501.pt`. The reader is tied to the exact frozen base checkpoint. Only controlled record/query use is verified; normal prompts may not activate it. Existing default generation is unchanged.

## Reproduce

```bash
python experiments/kv_certified_top2.py alice alice.txt checkpoints/v08-B-7407.pt checkpoints/native-stream-readout/alice-1501.pt
python experiments/kv_certified_top2.py oz oz.txt checkpoints/v08-oz-B-7407.pt checkpoints/native-stream-readout/oz-1501.pt
```

[Follow-up protocol](CERTIFIED_TOP2_PROTOCOL.md) · [Raw results and CLI checks](../results/certified-top2/) · [Fixed-seed opt-in readers](../checkpoints/certified-top2/). The controlled record format is documented in [source-slot attribution](ORACLE_SLOT.md).
