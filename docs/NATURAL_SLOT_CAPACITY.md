# Can a correct natural-prose memory slot help the tiny base?

See the [pre-registered protocol](NATURAL_SLOT_CAPACITY_PROTOCOL.md). All four modes share the same full lexical-evidence prompt within each reader/writer. The answer never enters model input. An offline oracle selects one **previous** slot containing the first character of the exact repeated target word, so this is a readout feasibility test, not a measure of autonomous retrieval. For 118 of the previously pinned 128 passages, the selection and nearby foil constraints pass. Foils are on average 1.25 KV slots away and share the character's within-slot position.

## Stage 1: forcing the exact previously observed slot does not help enough

| Base / extra reader | Off NLL | Live NLL | Correct slot NLL | Foil NLL | Gain over off [paired 95% interval] | Gain over foil [paired 95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| Alice / certified blend | 3.475 | 3.475 | 7.024 | 7.395 | −3.549 [−4.097, −3.018] | +0.371 [−0.259, +1.045] |
| Oz / certified blend | 3.405 | 3.405 | 6.960 | 7.722 | −3.555 [−4.119, −3.022] | +0.762 [+0.159, +1.358] |
| Alice / prose-native | 3.475 | 3.569 | 3.547 | 3.545 | −0.072 [−0.172, +0.020] | −0.002 [−0.028, +0.023] |
| Oz / prose-native | 3.405 | 3.437 | 3.428 | 3.432 | −0.023 [−0.073, +0.031] | +0.004 [−0.018, +0.025] |

NLL is first-character negative log probability in nats; lower is better. Gain is comparator NLL minus oracle NLL, so positive is better. Neither reader clears the required improvement over both controls in both replicas. Every arm produced zero fully correct greedy words in this sample. The certified reader can react to a relevant slot without improving the native prediction: it sometimes beats the foil, particularly on Oz, but it is sharply worse than leaving the reader off.

An exploratory check explains much of that penalty. The certified readout was supervised on **a/z** answers. For the 7 passages starting with a/z, forcing the source improves NLL by 2.67 and 2.59 nats on Alice and Oz respectively. For the other 111 it hurts by 3.94 nats on both books. This is a strong warning about applying that answer head outside its training task, not a result about whether bigger backbones could learn better retrieval. The prose-trained reader avoids that large penalty, but still gives no reliable correct-slot advantage.

Limits: the prior exact word is a lexical clue, not an annotated evidentiary proof. A single slot might contain only the first part of the word. The panel does not test a jointly trained open-vocabulary memory head or full-span retrieval. The forced readout is outside the normal certified gate and keeps native F2 unchanged. Do not generalize this negative result to all retrieval or infer model size caused it.

[Runner](../experiments/kv_natural_oracle.py) · [Alice per-passage metrics](../results/natural-slot-capacity/alice-oracle.json) · [Oz per-passage metrics](../results/natural-slot-capacity/oz-oracle.json).

## Stage 2: matched width test

Stage 1 triggered the preregistered compare-width follow-up. The [width-only runner](../experiments/kv_capacity_width.py) is running; do not interpret the oracle outcome as the result of this separate experiment.
