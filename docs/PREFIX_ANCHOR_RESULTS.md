# Freeze, blind-test, switch the cue, decide

[Fixed protocol](PREFIX_ANCHOR_PROTOCOL.md). Both studies reuse the identical seed-1501 checkpoint, frozen backbone and 0.009 probability mixture. No model or threshold was re-fit. Positive gain means smaller next-character NLL.

## 1. Blind existing natural prefix mode

| New book | Correct-unique gain / adoption | Wrong-unique gain | Unfiltered 256-case gain | Full suffix: real / foil / zero | Missing and ambiguous | Pass |
|---|---:|---:|---:|---:|---|---|
| Pride and Prejudice | +0.0338 / 100.0% | +0.0073 | +0.0043 | 67.4% / 20.8% / 70.8% | identical | no |
| The Secret Garden | +0.0339 / 100.0% | +0.0105 | +0.0085 | 63.2% / 29.9% / 65.3% | identical | no |

No cohort is pooled into the unfiltered survey. [Blind rows, input digests and gates](../results/prefix-anchor-123/blind.json).

## 2. Same history, different explicit anchor

| Held book | Cue-switch pairs | Both addresses correct | Both suffixes exact | Alternate-slot / zero pair exact | Next-char gain | Negative rows unchanged | Pass |
|---|---:|---:|---:|---:|---:|---:|---|
| alice | 114 | 100.0% | 7.0% | 0.0% / 0.0% | +0.0443 | 342 / 342 | no |
| oz | 116 | 100.0% | 9.5% | 0.0% / 0.0% | +0.0501 | 348 / 348 | no |

The two prompts in each pair contain the same naturally occurring history and same prefix letters; only the explicit equal-length anchor changes. Both exact answers require the withheld suffix and EOS, so an address match is not counted as an answer. The foil reads the other plausible pair while the same query remains in place. Negatives are missing associations, conflicting anchors or no explicit request. [Template and individual rows](../results/prefix-anchor-123/paired.json).

## 3. Decision

The precommitted explicit-anchor opt-in gate **does not pass**. The default generator and both existing weights stay unchanged. [Machine-readable decision](../results/prefix-anchor-123/decision.json).

### Why no promotion

- **The old natural-prefix mode does not pass blind transfer.** The same .009 mix has modest next-character gains in both unseen books and does not regress wrong-unique or unfiltered means. But the real-slot parallel suffix decoder is worse than the very same decoder with zeroed slots in **both** new books, by 3.5 and 2.1 percentage points. Do not attribute the next-character gains to reliably recovering whole values from distant KV. They do not, by themselves, validate a broader release.
- **The visible anchor solves the address on these explicit fixtures, not the answer.** The fixed grammar identifies both addresses in every tested pair and never changes the base forecast on the 690 negative rows. With the keys no longer ambiguous, the frozen reader only recovers both full suffixes (including EOS) on 7.0% / 9.5% of pairs. Gains beat both controls numerically, but neither meets the 10-point preregistered margin. This experiment separates a deterministic address mechanism from learned semantic interpretation and full-value decoding; do not lower the criterion to make the address score a release score.
- The candidate parser and raw results are retained as research code, **not a promoted opt-in feature**. Next, freeze this explicit address for diagnosis and improve the value/readout objective on correctly addressed confusable slots. Measure slot-only decoded suffix, EOS, and response with counterfactual K/V payloads. Hold out all four currently scored books where feasible and use new chapters/corpora for any revised model decision.

### Reproduce

Use the exact weights and SHA-pinned corpus files listed in the protocol and CPU PyTorch 2.10.0. Commands from the repository root:

```bash
base=checkpoints/natural-top2-width/natural-top2-16-1501.pt
head=checkpoints/natural-prefix-address/cue-1501.pt
python experiments/kv_natural_prefix_blind.py "$base" "$head" pride.txt garden.txt blind.json \
 --pride-sha 3f6bb9d6f78e0293b56acd4714dd68cb7d6d1d293402031ce9d5a216bcaf9d75 \
 --garden-sha 40709a2894f0816a97dd8a67d3082cfc4dac31e45b45ee55a908d62e1dd18c23
python experiments/kv_prefix_anchor_counterfactual.py alice.txt oz.txt "$base" "$head"
```
