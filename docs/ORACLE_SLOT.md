# Oracle-slot attribution: writing vs. routing vs. reading

Two matched interventions locate different faults. In the controlled test, unchanged held-out book prose carries two inserted randomized records. The answer is not a naturally occurring fact: it is a balanced code that can only be learned from the remote records. In the separate natural-text test, the probes make no such logical guarantee; they merely ask whether the old book-trained reader responds to a remote mention substitution.

## Controlled result

All conditions use actual accept-time native cache state. The oracle receives the location, never the character to be decoded. A trained binary MLP reads only that group's K/V; the separate learned Top-1 uses the same MLP on its chosen group. Top-2 mixes its two candidates first. The repaired writer is the existing accepted-observation blend plus direct residual of the final accepted token, not a new default or an increase in cache width. Both train and test draw randomized targets independently of the decoy. There are 128 held-out pairs in each book/phase, repeated over the three probe seeds.

| Book | Writer | Value position | Oracle accuracy | Oracle both | Learned Top-1 both | Learned Top-2 both | Routed Top-1 hit | Exact-equal source pairs |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Alice | native | first | 98.31% | 96.61% | 56.77% | 55.21% | 57.03% | 0/128 |
| Alice | native | last | 50.00% | 0.00% | 0.00% | 0.00% | 79.04% | 128/128 |
| Alice | accepted | first | 100.00% | 100.00% | 99.48% | 99.48% | 99.35% | 0/128 |
| Alice | accepted | last | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 0/128 |
| Oz | native | first | 90.62% | 81.25% | 57.81% | 54.69% | 66.67% | 0/128 |
| Oz | native | last | 50.00% | 0.00% | 0.26% | 0.00% | 58.85% | 128/128 |
| Oz | accepted | first | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 0/128 |
| Oz | accepted | last | 100.00% | 100.00% | 99.22% | 99.22% | 99.09% | 0/128 |

- **First character:** the Alice native oracle passes (96.61% of pairs), but learned Top-1 is 56.77%; this directly exposes a routing deficit with the same value reader. On Oz, even the oracle fails the preset threshold (81.25%), and learned Top-1 is 57.81%. The representation/decoder and routing can both matter.
- **Final accepted character:** all 128 paired source groups per book have bit-identical native K/V before and after changing the answer. The oracle is at 50% single-answer and 0% paired-answer accuracy. Selecting this slot more often cannot solve that: identical input cannot produce both different correct answers. This only establishes loss at the exact committed source group, not the impossibility of downstream copies.
- **Accepted-write candidate:** all four book/phase cells reached 100% oracle pairs, and learned Top-1 reached 99.22–100%. All oracle and routing gates pass in this controlled task. The early and zero-cache controls are exactly 50% single-answer and 0% paired-answer; these cannot use the evidence. The candidate combines observed-state blending and a final-token residual, so this experiment does not separately attribute the rescue to either one.


## Actual prose: force the edited mention's slots

The previous frozen seed-1501 **language** adapter receives either its usual shortlist, the exact groups containing the edit, or the same number of groups moved elsewhere in the eligible cache. There is no further fitting on these cases. The control addresses whether giving this existing adapter the position changes its behavior, not whether the position must semantically determine what the book would say.

Signed paired change in first-character log odds (nats; positive is toward the edit). All variants have 0% dual preferences here.

| Book / set | Pairs | Learned Top-2 | Forced source | Equal-sized other group(s) |
|---|---:|---:|---:|---:|
| Alice / names | 10 | -0.002190 | +0.006236 | +0.000001 |
| Alice / lexical | 7 | +0.001816 | -0.000305 | -0.000047 |
| Oz / names | 1 | -0.000007 | -0.001442 | -0.000024 |
| Oz / lexical | 17 | +0.000010 | -0.002509 | +0.000003 |

The real-text samples remain small, and the selected direction may not determine a natural continuation. This supplemental result is not entitled to override the ordinary-text A/B or the locked natural threshold. The new supervised reader is only for diagnosing the controlled task; do not present it as a general language-model gain.

Follow-up: [isolate both write changes and test the opt-in generation CLI](ACCEPT_WRITE_FACTORIZATION.md).

## Reproduce

Use the earlier pinned Gutenberg downloads `alice.txt` and `oz.txt`.

```bash
for b in alice oz; do
  w=checkpoints/v08-B-7407.pt
  [ "$b" != oz ] || w=checkpoints/v08-oz-B-7407.pt
  python experiments/kv_oracle_slot_probe.py "$b" "$b.txt" "$w" --writer native --prior "checkpoints/native-stream-readout/$b-1501.pt"
  python experiments/kv_oracle_slot_probe.py "$b" "$b.txt" "$w" --writer accepted
done
```

[Protocol committed before scoring](ORACLE_SLOT_PROTOCOL.md) · [Raw per-seed results](../results/oracle-slot/). Default weights and runtime are unchanged.
