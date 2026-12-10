# Visible-prefix natural-memory upgrade trial

[Protocol](NATURAL_PREFIX_ADDRESS_PROTOCOL.md). Real unaltered words, next-character gain relative to the same accepted-blend base. The route returns a location in an observed 192-character window, not the word suffix. Values below average three fixed seeds. Lower NLL is better, so positive gain means improvement.

| Held panel | Cases | Calibrated mix NLL gain / activation | Fixed 0.009 gain / activation | Fixed 0.20 gain / activation |
|---|---:|---:|---:|---:|
| alice_correct | 144 | +0.8762 / 100.0% | +0.0453 / 100.0% | +0.5325 / 100.0% |
| alice_wrong | 82 | +0.0241 / 100.0% | +0.0206 / 100.0% | +0.1125 / 100.0% |
| alice_ambiguous | 144 | +0.0000 / 0.0% | +0.0000 / 0.0% | +0.0000 / 0.0% |
| alice_absent | 144 | +0.0000 / 0.0% | +0.0000 / 0.0% | +0.0000 / 0.0% |
| alice_survey | 256 | +0.1540 / 18.8% | +0.0073 / 18.8% | +0.0922 / 18.8% |
| oz_correct | 144 | +0.8475 / 99.8% | +0.0519 / 100.0% | +0.5322 / 100.0% |
| oz_wrong | 144 | -0.0195 / 98.4% | +0.0090 / 100.0% | +0.0703 / 100.0% |
| oz_ambiguous | 144 | +0.0000 / 0.0% | +0.0000 / 0.0% | +0.0000 / 0.0% |
| oz_absent | 144 | +0.0000 / 0.0% | +0.0000 / 0.0% | +0.0000 / 0.0% |
| oz_survey | 256 | +0.0333 / 19.9% | +0.0023 / 20.3% | +0.0290 / 20.3% |

| Held correct-unique panel | Exact remaining suffix: real slots / disjoint foil / zero slots |
|---|---:|
| alice_correct | 64.1% / 27.3% / 62.0% |
| oz_correct | 63.0% / 28.5% / 60.4% |

Precommitted policy decision: **capped**. All missing or ambiguous rows returned the identical base prediction. The next-character rule and the whole-suffix diagnostic are separate. The suffix head predicts a parallel string and end marker, not a general free-running generator.

Calibration by seed (reader confidence floor, native support floor, mixture mass):
- 1501: 0.0, 0.0, 0.5.
- 1517: 0.25, 0.0, 0.5.
- 1531: 0.25, 0.0, 0.5.

Individual held gate (not just averaged): 1501: pass, 1517: fail, 1531: fail.

Raw data: [1501](../results/natural-prefix-address/seed-1501.json), [1517](../results/natural-prefix-address/seed-1517.json), [1531](../results/natural-prefix-address/seed-1531.json). [Panel IDs and aggregate](../results/natural-prefix-address/summary.json).

## What is upgraded

The fixed **0.009** probability mixture clears the preregistered natural-prefix gate on both held books. The more aggressive calibrated policy does not: Oz wrong-unique NLL regresses by 0.0195 nats. We did not promote it or change the default generator. The survey improvement is modest, as expected for an opt-in single-character adjustment that is active on about one fifth of natural positions. This is not a result for general semantic retrieval.

The [packaged seed-1501 head](../checkpoints/natural-prefix-address/cue-1501.pt) passes the gate on its own: correct-unique gains are +0.0455/+0.0527 nats on Alice/Oz, wrong-unique gains +0.0207/+0.0099, and unfiltered survey gains +0.0080/+0.0030. Its suffix exactness on each book is 65.3%; zero-slot controls are 61.1%/56.3%, and disjoint foils 27.8%/25.0%. The other two trained seeds pass the character gain and harm checks but do not both beat the zero-slot exact control: keep those full results visible rather than claiming that suffix recovery is resolved for every initialization.

The index consults text already present in the actual prompt to find a unique earlier spelling and determine its address, but never passes the spelling's suffix to the neural readout. It passes observed letters, source offset and two latent K/V entries. This is intentionally a narrow hybrid, not a claim of learned semantic addressing or exclusive latent storage. Because the output is a mixture with 99.1% base probability, any given target probability is at least 99.1% of what the base assigns. The 0.00905 nats approximate worst-case additional NLL is a documented constraint of **this opt-in**, not a suppression or change to normal inference. Missing or ambiguous evidence uses the entire base distribution, unchanged.

## Opt-in entry point

With PyTorch 2.10.0 CPU, a text file containing at least 192 characters, and ending in a naturally observed incomplete word of two or three letters:

```bash
python experiments/kv_natural_prefix_optin.py \
  checkpoints/natural-top2-width/natural-top2-16-1501.pt \
  checkpoints/natural-prefix-address/cue-1501.pt prompt.txt
```

This runs one next-character forecast on the last 192 normalized characters, and prints whether the extra result was applied. It does not substitute for ordinary long-context generation. The packaged weights' SHA-256 is `ad30d8b84dc4bc0512cbf659dd7c752f3dc53381547a2d8dd2f2e8b736d4b9c3`. The checkpoints and reports reproduce from the same pinned Alice/Oz corpus files:

```bash
model=checkpoints/natural-top2-width/natural-top2-16-1501.pt
python experiments/kv_natural_prefix_address.py alice.txt oz.txt "$model" /tmp/cue-study --capture
python experiments/kv_natural_prefix_address.py alice.txt oz.txt "$model" /tmp/cue-study
```

Further work should improve evidence selection beyond literal word prefixes without losing the checked no-evidence fallback, and verify suffix benefits on additional corpora and initializations.

The delivered opt-in API was independently called on 30 reconstructed held prefixes (three from every panel in both books). It reproduced the raw run's next-character NLL to within 5.37e-7 nats, with identical decisions to apply the extra read. The real CLI also loaded and ran the shipped weight file. To repeat the API check:

```bash
python experiments/verify_natural_prefix_optin.py alice.txt oz.txt \
  checkpoints/natural-top2-width/natural-top2-16-1501.pt \
  checkpoints/natural-prefix-address/cue-1501.pt results/natural-prefix-address/seed-1501.json
```

[Later blind transfer: next-character gains hold on two new books, but full-suffix validation does not](PREFIX_ANCHOR_RESULTS.md). This remains a narrow experimental opt-in.
