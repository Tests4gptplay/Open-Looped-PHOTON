# Matched continued reader training: dose confirmation

The first reader comparison found a clear C boundary advantage and nearly perfect C addressing, but C full-value performance and absence detection were not stable enough. This continuation asks whether optimization alone can improve them. Neither parent nor reader architecture is changed.

1. Rerun each exact B/C reader training trajectory from its original initialization with the very same 1,536 examples, AdamW, order, seed, and batch size. Replay through update 1,100 must exactly match all tensors in the archived original reader. Continue to the fixed final step **3,300**, without restarting the optimizer or introducing samples. The already archived 1,100-step reader is the control. No intermediate model selection.
2. Score both checkpoints once on the same independent Crime and Punishment (#2554) and War and Peace (#2600) carriers, not the books used to choose the continuation. Corpus digests are enforced in the script. Both lengths (40 primary, 64 extrapolation) have 128 families/book, paired across arms and budgets, same three seeds. No training on these books or tuning after their outcomes.
3. Retain the original absolute and relative 40-character gate, including ≥50% full joint, ≥95% null routing/stop and irrelevant-edit preservation, ≥5 points over the peer on both books and a positive paired interval with all seeds agreeing in sign. If not passed, report directly whether differences persist and where the absolute performance or controls fail. This is the marked retrieval task with an extra readout, not the native generator.

```sh
python experiments/kv_bc_matched_reader_extension.py DATA --arm C --seed 8441 --original checkpoints/bc-matched-reader/C-8441.reader.pt --save C-8441.extended.pt > OUT/C-8441.json
# Repeat for the remaining matched arms/seeds.
python experiments/kv_bc_matched_reader_extension.py OUT --aggregate
```
