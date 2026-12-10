# A fixed-reader test of reranking and abstention

[Protocol](NATURAL_ROUTING_GUARD_PROTOCOL.md). Recreated the three previous readouts: training sample hashes and traces matched exactly; the original blend Alice live losses matched within 1e-5. All held rows below use the same writer, frozen backbone and readout per seed. Only the router and when to apply the read change. Thresholds were fixed on separate Alice-training calibration windows.

| Held set | Policy | Gain vs no read (nats) [95% paired interval] | Active | Hits before → after gate |
|---|---|---:|---:|---:|
| alice | baseline | +0.0830 [-0.1464, +0.3020] | 52.9% | 19.0% → 13.3% |
| alice | recalibrate | +0.0000 [+0.0000, +0.0000] | 0.0% | 19.0% → 0.0% |
| alice | old_rank_utility | +0.0229 [+0.0053, +0.0446] | 2.1% | 19.0% → 0.8% |
| alice | new_rank_utility | +0.0089 [+0.0000, +0.0223] | 0.5% | 13.0% → 0.0% |
| oz | baseline | +0.0671 [-0.1317, +0.2721] | 43.5% | 13.3% → 6.8% |
| oz | recalibrate | +0.0000 [+0.0000, +0.0000] | 0.0% | 13.3% → 0.0% |
| oz | old_rank_utility | -0.0029 [-0.0152, +0.0056] | 0.8% | 13.3% → 0.0% |
| oz | new_rank_utility | +0.0000 [+0.0000, +0.0000] | 0.0% | 13.3% → 0.0% |
| lambada | baseline | -1.0660 [-1.8046, -0.4286] | 40.0% | 5.3% → 0.0% |
| lambada | recalibrate | +0.0000 [+0.0000, +0.0000] | 0.0% | 5.3% → 0.0% |
| lambada | old_rank_utility | +0.0076 [+0.0000, +0.0228] | 1.3% | 5.3% → 0.0% |
| lambada | new_rank_utility | +0.0000 [+0.0000, +0.0000] | 0.0% | 4.0% → 0.0% |
| alice_no_repeat | baseline | -0.3968 [-0.6337, -0.1863] | 27.6% | n/a |
| alice_no_repeat | recalibrate | +0.0000 [+0.0000, +0.0000] | 0.0% | n/a |
| alice_no_repeat | old_rank_utility | -0.0116 [-0.0319, +0.0000] | 0.5% | n/a |
| alice_no_repeat | new_rank_utility | +0.0000 [+0.0000, +0.0000] | 0.0% | n/a |
| oz_no_repeat | baseline | -0.6048 [-0.8391, -0.3739] | 36.5% | n/a |
| oz_no_repeat | recalibrate | +0.0000 [+0.0000, +0.0000] | 0.0% | n/a |
| oz_no_repeat | old_rank_utility | -0.0143 [-0.0376, +0.0008] | 0.8% | n/a |
| oz_no_repeat | new_rank_utility | -0.0064 [-0.0191, +0.0000] | 0.3% | n/a |

Higher gain is better. Intervals resample the same observed prefixes after averaging heads over their three fixed seeds. Active hit counts only the rows that choose the true two-slot address and pass the gate. Unconditional hits do not show that a slot was used.

| Calibration thresholds selected per seed (1501 / 1517 / 1531) | Threshold | Pass on held rule |
|---|---:|---|
| baseline | 0.0 / 0.0 / 0.0 | no |
| recalibrate | off / off / off | no |
| old_rank_utility | 0.4 / 1.5 / 1.0 | no |
| new_rank_utility | 1.5 / 1.5 / 0.65 | no |

Offline ceiling (not an available test-time decision):
- alice: the true-source-only read gains +0.4946 nats vs no read. Choosing either no read or the best slot **using the future label** would gain +1.6935.
- oz: the true-source-only read gains +0.5489 nats vs no read. Choosing either no read or the best slot **using the future label** would gain +1.7098.
- lambada: the true-source-only read gains -0.8125 nats vs no read. Choosing either no read or the best slot **using the future label** would gain +0.7504.

Raw: [seed 1501](../results/natural-routing-guard/seed-1501.json), [seed 1517](../results/natural-routing-guard/seed-1517.json), [seed 1531](../results/natural-routing-guard/seed-1531.json). [Aggregates and partition item IDs](../results/natural-routing-guard/summary.json).

## Interpretation

- Recalibrating the old gate selects off in all three seeds. It eliminates the regression by eliminating every extra contribution; that is not a successful reader.
- Using the old rank and a learned utility gate reduces no-repeat activation from 27.6% / 36.5% to 0.5% / 0.8%, but it also reduces positive activation to 2.1% / 0.8%. The Alice gain is only +0.0229 nats and the Oz gain is −0.0029. The remaining no-repeat regression still exceeds the preregistered tolerance in both books. Rare, damaging accepted cases matter even when activation is low.
- The new reranker does not recover the exact-source routing gap. Before gating, held Alice exact-source recall drops from 19.0% to 13.0%; held Oz stays at 13.3%. Utility gating admits almost nothing, so it cannot realize the large true-source benchmark gains on either book. The oracle itself hurts on the narrow LAMBADA subset, which cautions against broadening the conclusion.
- Do not promote any variant. Another gate threshold alone is not supported as the next main investment. Verify that a query's observable evidence can identify a useful slot: use pairs with a real observable cue and hard confusable alternatives, test whether the evidence counterfactual flips a preference over the query's **base** forecast, then add natural ambiguous cases where keeping the base forecast is correct. Check candidate reach and result utility separately. No baseline, record write, or archived model changed.

## Reproduce

Use the feature capture from [the preceding protocol](NATURAL_BLEND_TRANSFER.md), including both original writer feature files. The smoke output matched in a clean checkout.

```bash
python experiments/kv_natural_routing_guard.py alice.txt oz.txt lambada_test.jsonl checkpoints/natural-top2-width/natural-top2-16-1501.pt /tmp/natural-blend-cache /tmp/natural-routing-guard
```
