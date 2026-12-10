# Preregistered B/C comparison with matched routing and value heads

The previous native-generator curriculum yielded zero counterfactual families on both writers. Here we **freeze all six archived adapted backbones**, with the same Loop depth 2, and fit a new, matched readout to each. The aim is to distinguish writing, locating and decoding. This is not a promotion or a natural-language benchmark. B/C already co-adapted separately in their frozen parents; the two-slot reader comparison therefore tests those pipelines, not a pure surgical write swap under fixed parent weights.

## Training

- Identical head architecture (matching adjacent pair router and small autoregressive GRU value decoder with full-vocabulary output), identical initial head tensors per corresponding seed, identical 1,100 AdamW updates and batch size 64. Frozen writer and no new KV channels. Heads receive committed K/V only; routing receives the observed query digit. No raw history, ground-truth value, source ID, or forced output characters reach the scored inference. During training, source supervision teaches the record-key classifier, pair/null selection and value decoder. A separate head sees exactly the first record slot and learns just the first (boundary) character.
- 1,536 marked training examples per seed (8,400 marked examples per parent during the earlier curriculum, a separate run). Freshly generated from Alice fit and Dorian Gray; context lengths 32/40/48, 512 each. Every candidate adjacent pair is considered, with a learned null candidate. The saved writer, ordered data and update indices, initial tensors and fixed settings are recorded. A successful missing key must route to null and generate a period as its first token.
- At inference, select a pair from observed digit + K/V and decode greedily, feeding back generated characters only. Independently score the same model with the correct pair and the known wrong pair as **diagnostics**, not end-to-end performance. The single-slot boundary diagnostic uses the same learned **two-slot router** but its value reader accesses only the selected record's first slot; also report an oracle-address variant. Compare response to editing the boundary character while other history and query remain unchanged. Contrast how often that exact first committed slot changes.

As a separate causal write check, hold the C-8441 tensors fixed, toggle only B-vs-C write behavior, and run the same 40-character development boundary edits. Report first-slot changes and require all earlier slots to remain identical. This audit does not pick a generation winner.

## Holdouts and decision rule

- War of the Worlds (#36, descriptive development panel), Great Expectations (#1400) and Around the World in Eighty Days (#103, one-shot held books not used in training or threshold setting). Each book/length uses 128 families, 64 near and 64 far, with independently randomized carriers/keys relative to the prior round. No teacher-forcing or oracle in actual retrieval. Measure exact three characters **and** delimiter, all three one-field edits + original + key-flipped request jointly, missing-key null and stop, and decoy/foil edit preservation conditional on a correct original. Also record slot accuracy, oracle-address exact scores, incorrectly addressed values, and per-field outcomes. Width 40 is primary; 64 reports extrapolation separately.
- **Two-slot reader candidate:** at width 40, candidate beats the other by ≥5 percentage points in joint accuracy on **each** untouched book, with a positive paired family-bootstrap lower bound (95%, 5,000 draws; averaging the three fixed seeds before resampling) and all seeds independently agreeing in direction on both books. Candidate's mean joint accuracy must also reach ≥50% on each book, with ≥95% null routing, missing stop and conditional irrelevant-edit preservation. No extension to 64 or plain text without separate evidence.
- **One-slot value budget:** in the same two books at width 40, report a boundary-specific winner only with ≥20 points paired first-character advantage (both original and edited answered correctly), positive paired lower bound, and same direction on all seeds for both books. This is a statement about access to the first committed KV slot once found, not a claim to read the whole record with one slot or that the production B/C default should change. A writer may win this criterion without winning the two-slot system criterion. No downstream or natural-language claims.

See corpus digests in the previous protocol's script. With DATA containing the pinned ID.txt files:

```sh
python experiments/kv_bc_matched_reader.py DATA --arm B --seed 8441 --save B-8441.reader.pt > OUT/B-8441.json
# Repeat for B/C and 8441/8461/8489.
python experiments/kv_bc_matched_reader_summary.py OUT
```
