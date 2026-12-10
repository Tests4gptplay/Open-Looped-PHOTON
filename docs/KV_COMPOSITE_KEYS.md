# Ordered composite keys at variable record positions

This experiment follows the [protocol recorded before scoring](COMPOSITE_KEY_PROTOCOL.md). It tests whether a two-token key can address a streamed RecGen slot when the key/value fields are not at fixed offsets. It does not test natural-language role induction.

## What the model can and cannot see

A record is a rotation of four accepted characters: `:<key1><key2><value>`. The mark is part of the supplied sequence. A deterministic parser locates it and reads the subsequent roles cyclically; it does not get the evaluator's source slot, rotation index, or answer label. Each rotated record is appended once. Keys and values share the alphabet a–h, values are independent draws (duplicates allowed), and cache positions are randomly assigned. Every prompt includes two reversal pairs: AB/BA and AC/CA. AB and AC share the first token by construction.

The token embeddings and v0.8-B backbone are frozen. K stores a key residual and V stores a value residual in the same-width slot; previous slots are unchanged. At the query, the reader encodes two observed tokens using the same function used by the writer, compares against all slots, and produces full 47-way logits. There is no known-slot read. Three arms use the same value-reader parameters and training budget: fixed fields, delimiter plus unordered key, and delimiter plus ordered key (concatenated embedding subspaces). These are designed mechanisms rather than capabilities learned end to end.

## Split and controls

- CPU FP32; 600 updates, batch 64, three reader seeds per frozen base. Two training sets (256 contexts each) use rotations 0/1/2 and delay settings 2 and 4. Each test has 96 new contexts and 384 greedy answers.
- An even/odd partition holds out whole two-token keys: 24 training combinations, 32 disjoint held-out combinations, with all eight individual characters present in each half. A separate test puts **all** records at rotation 3 and keeps the same held-out key partition at delay 12. It combines two shifts; the unseen-key-only test isolates composition from the joint condition.
- Target and irrelevant swaps recompute the actual writer on a counterfactual accepted record, then replace only that K/V slot at readout. Other state is unchanged. A reverse-query control uses the same memory, and measures both answers on cases where the reversed key has a different value.
- No-KV, marker removal, and order-insensitive coding are retained even when they fail. Marker removal disables the explicit parser signal and is a stress test for this candidate, not a claim that a model trained from scratch on unmarked records cannot find structure. No scores select the checkpoint; seed 1501 was preselected.
- [Split audit](../results/composite/composite-split-audit.json) independently checks zero shared raw streams, zero held-out pair overlap, role marker counts, and rotation inventories; it records hashes of the tensors.

## Results

Three-seed means (Alice / Oz frozen base). “Correct after both” requires the original response to be correct and the changed target value to be read correctly after the slot replacement. Irrelevant-slot invariance should be read alongside accuracy: a wrong but constant answer can also be invariant.

| Arm | Unseen compositions, seen rotations | New compositions + new rotation + longer delay | Correct before and after target swap on joint shift | Irrelevant slot invariant on joint shift | Both reversed-key answers right when values differ |
|---|---:|---:|---:|---:|---:|
| Fixed positions | 39.41% / 41.32% | 14.50% / 12.93% | 0.00% / 0.00% | 94.18% / 91.84% | 1.75% / 2.34% |
| Delimiter, unordered key | 54.43% / 55.12% | 55.56% / 53.91% | 37.93% / 35.50% | 67.62% / 66.75% | 19.30% / 21.83% |
| Delimiter, ordered key | 99.83% / 99.74% | 100.00% / 99.91% | 100.00% / 99.74% | 100.00% / 100.00% | 100.00% / 99.81% |

Removing the marker dropped the ordered variant to **14.24% / 14.50%**, with **0%** correct both before and after the target change. Removing KV entirely in the marked joint-shift test gave **12.67% / 11.63%**. These negatives should not be hidden by quoting just the marked score. Here the model used both token identities in order, with a shared designed encoding and a **visible, rule-parsed record delimiter**. It did not learn to discover key/value roles in unmarked text. No promotion to the default model.

## Reproduce

CPU PyTorch 2.10 as in the main README. From a clean clone:

```sh
(cd checkpoints && sha256sum -c SHA256SUMS.txt)
python experiments/kv_composite_split_audit.py
python experiments/kv_composite_keys.py checkpoints/v08-B-7407.pt --load checkpoints/composite/composite-alice-ordered.pt
python experiments/kv_composite_keys.py checkpoints/v08-oz-B-7407.pt --load checkpoints/composite/composite-oz-ordered.pt
# Full matched seed sweep, including the negative controls:
python experiments/kv_composite_keys.py checkpoints/v08-B-7407.pt
python experiments/kv_composite_keys.py checkpoints/v08-oz-B-7407.pt
```

The loader verifies the base checkpoint hash and takes a fresh stream split with held-out composition and rotation. The two published adapters use seed 1501, not a best-seed selection. [Full runs, split audit, and fresh-load checks](../results/composite/).
