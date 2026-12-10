# Accepted-block re-encoding: minimal passing writer

## Decision

Expose **accepted-block re-encoding only** as an experimental B-checkpoint switch. Do not add the direct tail embedding residual to this switch, do not change the default writer or Top-K, and do not interpret the controlled retrieval result as ordinary-text benefit.

When a group is actually accepted, the opt-in writer encodes its observed characters (including the last one), blends with the predicted bottleneck at 0.5, and commits one group through the existing C2/F2 path. It retains the predicted local fine state. Neither prediction nor partial accept can install a new KV group. It adds no parameters or persistent KV bytes, but does add a local encoding pass per completed group. Prompt prefill for the opt-in goes through the same accept path as generation rather than bypassing it via bulk prefill. The default prefill path stays unchanged.

## Four-way ablation

Each entry is **oracle pair accuracy / learned Top-1 pair accuracy**, averaged across the three locked seeds for a given book and phase. Exactly the prior training/test data, base models and reader budgets are used.

| Writer | Alice first | Alice last | Oz first | Oz last | All seeds passed? |
|---|---:|---:|---:|---:|---|
| native | 96.61% / 56.77% | 0.00% / 0.00% | 81.25% / 57.81% | 0.00% / 0.26% | no |
| blend | 100.00% / 99.74% | 100.00% / 100.00% | 100.00% / 99.22% | 100.00% / 100.00% | yes |
| tail | 93.49% / 83.07% | 100.00% / 90.36% | 66.41% / 57.03% | 100.00% / 79.17% | no |
| blend-tail | 100.00% / 99.48% | 100.00% / 100.00% | 100.00% / 100.00% | 100.00% / 99.22% | yes |

- Native and combined-writer per-seed outputs exactly reproduced the prior oracle study.
- Direct V-only preserves the original K and makes the final accepted character readable when given the source (100% paired accuracy at the tail). But learned addressing/readout remains below the locked gate in both books; reading another slot is not fixed by changing source V alone. The selector uses the whole K/V, so this does not prove that the native K alone causes the deficit.
- Re-encoding restores the final-token difference in the committed K/V and passes every book/phase/seed. The direct-tail residual is **not necessary** for this controlled test. Existing combined and V-only policies remain available for experiments, not through the promoted opt-in switch.

## Actual generation entry point

```bash
python experiments/generate.py checkpoints/v08-B-7407.pt "once more the" --characters 24 --recgen-write accepted-blend
```

Omitting the flag is identical to `--recgen-write native`. The opt-in accepts B checkpoints only. A/B default behavior was checked on both books under greedy and seeded sampling against the previous public CLI; all eight output comparisons matched exactly. For an opt-in B checkpoint, actual greedy CLI output matches direct stream generation. The [contract outputs](../results/accept-write-factorization/) additionally check stale rejection, read-only prediction, partial accept, one full commit, old-slot immutability, paired last-token change, causality, prompt routing and greedy replay.

Follow-up: [same-budget natural-text promotion test](ACCEPT_BLEND_PROMOTION.md).

## Reproduce the controlled matrix

Use the same chapter files as [the oracle study](ORACLE_SLOT.md).

```bash
for b in alice oz; do
  w=checkpoints/v08-B-7407.pt; [ "$b" != oz ] || w=checkpoints/v08-oz-B-7407.pt
  for policy in native blend tail blend-tail; do
    python experiments/kv_accept_write_factorization.py "$b" "$b.txt" "$w" "$policy"
  done
  python experiments/check_recgen_commit_write.py "$w"
done
```

[Locked protocol](ACCEPT_WRITE_FACTORIZATION_PROTOCOL.md) · [Per-seed results](../results/accept-write-factorization/). The first/last phases are controlled proof of readout under assigned keys and values, not natural-language promotion evidence.
