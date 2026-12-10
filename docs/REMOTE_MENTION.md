# Natural remote mentions: paired counterfactual result

The [earlier book test](NATIVE_STREAM_READOUT.md) rewarded generic next-character prediction. This test instead changes one upstream occurrence of an actual word in a natural text prefix. The last 40 characters are identical. The scored character is the first character of the target or equal-length foil; no answer character is accepted before prediction. We record the movement in log odds, not whether a counterfactual sentence is factually guaranteed to continue with the foil.

We committed the [named-mention rules](REMOTE_MENTION_PROTOCOL.md) before evaluating. The eligibility count was too small, so we registered a distinct [lexical supplement](REMOTE_LEXICAL_PROTOCOL.md) before looking at its outcomes. It broadens the vocabulary from names and roles to recurring train-vocabulary words. The original thresholds and population remain unchanged; outcomes are not pooled for promotion.

## Results

Paired preference movement in nats; positive means the model shifts its preference toward the edited word. Adapter columns use the mean of three original fitting seeds.

| Diagnostic | Book | Pairs | Native | Local | Dense | Top-2 | Shifted Top-2 |
|---|---|---:|---:|---:|---:|---:|---:|
| names | Alice | 10 | -0.000001 | -0.000001 | -0.000362 | -0.001563 | -0.002425 |
| names | Oz | 1 | -0.000004 | -0.000010 | +0.005390 | -0.000015 | -0.000008 |
| lexical | Alice | 7 | -0.000013 | -0.000002 | +0.000184 | -0.001835 | -0.000031 |
| lexical | Oz | 17 | +0.000010 | +0.000013 | -0.000625 | +0.000463 | +0.002491 |

- None of the four study/book combinations reached the preregistered minimum of 24 pairs per book. No arm got both paired preferences right on any of these cases. The near-only control had exactly identical logits and zero movement when both sides used identical batch shapes. These observations are descriptive, not a powered absence-of-effect result.
- All adapters reused the original train windows and training schedules. The seed-1501 rerun Top-2 weights matched the saved public snapshots bit for bit; the live stream matched the cached feature readout. Original offsets, foils, evidence gaps, and per-pair log odds are published. Offsets are in normalized held-out chapter text.
- The edit can change the wording's plausibility; it is not a naturally annotated coreference question. Candidate names and foil rules can introduce language priors, and overlapping windows and reused sources are not independent. The signed paired change controls a static preference but does not remove all such limitations.

## Exploratory slot check (not a promotion criterion)

Across the 35 study cases, including any overlap, 35 had a measurable native V change in a committed group covering the edited span. The fixed seed-1501 Top-2 shortlist touched a group covering that span in 4/35 original and 5/35 edited contexts. This shows the edit affects stored tensors but the shortlist usually does not touch the directly edited groups. It does not prove those groups contain a decodable word identity, nor that nearby later groups cannot carry the signal. The next discriminating test would use many source-independent natural pairs with demonstrable far-evidence dependence, and compare ordinary vs oracle selection of the edited span before changing the model again.

The previous default decision stands; this experiment does not establish that distant evidence is useless.

Follow-up: [force the source slot and test the accepted-write intervention](ORACLE_SLOT.md).

## Reproduce

Use the repo's pinned Gutenberg edition files `alice.txt` and `oz.txt`, then run:

```bash
for tag in alice oz; do
  base=checkpoints/v08-B-7407.pt
  [ "$tag" != oz ] || base=checkpoints/v08-oz-B-7407.pt
  for study in names lexical; do
    python experiments/kv_remote_mention.py "$tag" "$tag.txt" "$base" "checkpoints/native-stream-readout/$tag-1501.pt" --study "$study"
  done
  python experiments/kv_remote_mention_audit.py "$tag" "$tag.txt" "$base" "checkpoints/native-stream-readout/$tag-1501.pt"
done
```

[Raw cases and per-seed scores](../results/remote-mention/).
