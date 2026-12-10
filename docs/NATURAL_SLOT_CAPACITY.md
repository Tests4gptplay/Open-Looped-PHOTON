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

The two widths have **12,373** and **43,001** parameters (3.48×). They were trained from random initialization on the same 23,040 supervised Alice characters per run (240 steps), with matching actual input/target tensor hashes. All six runs passed exact greedy replay and the future-token causality check. The held book panels each score 2,048 characters; the lexical continuation panel scores 118 first characters. Seeds vary initialization, not the training windows.

| Held data | Small NLL | Wider NLL | Small acc | Wider acc | Wider gain in NLL by seed (7407 / 7417 / 7433) |
|---|---:|---:|---:|---:|---:|
| Alice | 2.6180 | 2.4763 | 28.35% | 31.15% | +0.1316 / +0.1052 / +0.1884 |
| Oz | 2.5963 | 2.4747 | 26.55% | 29.35% | +0.1064 / +0.0769 / +0.1816 |
| Lexical, 40 chars | 3.4909 | 3.4239 | 5.08% | 5.08% | +0.0800 / +0.0899 / +0.0312 |
| Lexical, 256 chars | 3.4910 | 3.4237 | 5.08% | 5.08% | +0.0801 / +0.0900 / +0.0316 |

Long-context gain (40-char NLL minus 256-char NLL; positive favors a longer context):
- Small: -0.00015, +0.00002, -0.00002 nats.
- Wider: +0.00001, +0.00011, +0.00042 nats.

All raw runs: [1× / 7407](../results/natural-slot-capacity/width-1-7407.json), [2× / 7407](../results/natural-slot-capacity/width-2-7407.json), [1× / 7417](../results/natural-slot-capacity/width-1-7417.json), [2× / 7417](../results/natural-slot-capacity/width-2-7417.json), [1× / 7433](../results/natural-slot-capacity/width-1-7433.json), [2× / 7433](../results/natural-slot-capacity/width-2-7433.json).

### Interpretation and decision

The wider base wins all three pairs on both held books, including Oz unseen at training time. It also puts more probability on the target first character in the natural probe for all three seeds, but greedy first-character accuracy stays at 6/118 for both sizes. More importantly, the small NLL change when expanding the prefix from 40 to 256 characters (absolute value ≤0.00043 nats across runs) is much smaller than the width gain, and the width gain already appears at 40 characters. This supports width helping ordinary character prediction under the fixed budget, not width making the model use the distant clue.

These are different experiments. Stage 2 does not attach a retriever to the wider base or train it on 256-character streams. It cannot rule out scale or long-context training helping retrieval. Stage 1 indicates that routing alone cannot rescue the existing narrow-answer readout. A useful next test is a reader trained for full-alphabet or whole-span natural continuation, with same-query source and nearby foil controls, matched at both widths. Do not promote either research configuration to the default on this evidence.

The Alice forced-slot full JSON was reproduced byte-for-byte in a fresh clone. The wider 7407 smoke JSON was also reproduced byte-for-byte. Run the same commands with PyTorch 2.10.0 CPU, the original [Gutenberg Alice](https://www.gutenberg.org/cache/epub/11/pg11.txt), [Gutenberg Oz](https://www.gutenberg.org/cache/epub/55/pg55.txt) and the SHA-pinned [LAMBADA JSONL](https://openaipublic.blob.core.windows.net/gpt-2/data/lambada_test.jsonl). The runners do not write checkpoints or change the normal generator.

```bash
python experiments/kv_natural_oracle.py alice alice.txt checkpoints/v08-B-7407.pt checkpoints/certified-top2/alice-1501.pt checkpoints/native-stream-readout/alice-1501.pt lambada_test.jsonl
python experiments/kv_natural_oracle.py oz oz.txt checkpoints/v08-oz-B-7407.pt checkpoints/certified-top2/oz-1501.pt checkpoints/native-stream-readout/oz-1501.pt lambada_test.jsonl
for s in 7407 7417 7433; do
  for w in 1 2; do
    python experiments/kv_capacity_width.py alice.txt oz.txt lambada_test.jsonl "$w" "$s"
  done
done
```
