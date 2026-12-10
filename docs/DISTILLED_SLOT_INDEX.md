# A separate coarse slot index trained from a dense reader

**Scope:** an opt-in CPU experiment on compact shadow KV, not the default v0.8-B reader, not a speed benchmark, and not language-model training.

The old answer-only joint probe often knew how to read a correct block when given one but could not find it reliably. We borrowed the *dense teacher → independent indexer → sparse adaptation* sequence from published sparse-attention work (see the [locked protocol and references](DISTILLED_SLOT_INDEX_PROTOCOL.md)). We did not reuse their code or weights.

## What changed

- **Dense reader:** 200 updates learning to recover answers when given the correct block, then 300 dense updates with answer and slot supervision. The validation gate checks ordinary and oracle readout, counterfactual target swaps, and unrelated-slot changes before permitting any distillation.
- **Separate indexer:** four normalized query/key heads with ReLU scores and learned query-dependent head weights. It sees detached set summaries from the frozen reader. At read time it scans coarse keys, chooses two slots, and mixes only their 16-wide values; the reader's prediction head maps the result to a token. The dense teacher's attention logits are not needed at inference.
- **Matched comparison:** 300 dense warm-up and 500 hard Top-2 updates for both indexers. Both consume the same answer minibatches in the same order. Only the distillation arm adds KL to the teacher's dense distribution. Continued KL keeps a gradient for missed slots; answer CE only receives the selected values in the sparse phase. Each index has 7,620 trainable parameters, plus the shared frozen reader. Experimental keys are 32-wide rather than the dense probe's 16-wide keys; this experiment does not establish a memory saving.

## Results on held-out shuffled fields

Both character checkpoints are frozen. Each seed is an independent optimization run. The final test contains 256 query instances per seed with 38 slots. Record and query fields use an unseen permutation, but the symbol vocabulary, record format, and field roles are unchanged. “Target pair” requires the original prediction and the corresponding prediction after replacing only the target value both to be correct. “Oracle” restricts the reader to the correct block only for evaluation.

| Base | Seed | Arm | Answer | Top-1 | Top-2 | Target pair | Oracle | Unrelated unchanged | No KV |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Alice | 1501 | teacher | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 16.80% |
| Alice | 1501 | answer_only | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 16.80% |
| Alice | 1501 | distilled | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 16.80% |
| Alice | 1517 | teacher | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 17.58% |
| Alice | 1517 | answer_only | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 17.58% |
| Alice | 1517 | distilled | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 17.58% |
| Alice | 1531 | teacher | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 14.06% |
| Alice | 1531 | answer_only | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 14.06% |
| Alice | 1531 | distilled | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 14.06% |
| Oz | 1501 | teacher | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 14.06% |
| Oz | 1501 | answer_only | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 14.06% |
| Oz | 1501 | distilled | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 14.06% |
| Oz | 1517 | teacher | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 17.58% |
| Oz | 1517 | answer_only | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 17.58% |
| Oz | 1517 | distilled | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 17.58% |
| Oz | 1531 | teacher | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 14.06% |
| Oz | 1531 | answer_only | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 14.06% |
| Oz | 1531 | distilled | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 14.06% |

- All six teacher runs passed the validation gate. All six runs in **each** student arm reached 100% for answer, Top-1, Top-2, and target-pair accuracy. The non-target changes did not alter the predicted answer. Without the sidecar KV, mean accuracy fell to 15.69%.
- Both arms already met the sampled validation criterion (>=95% answer and >=90% target pair) at update 100, the first logged checkpoint. Distillation increased the mean correct-vs-hardest-distractor logit margin from 4.96 to 7.48 and reduced mean routing entropy from 0.146 to 0.027 nats. This is sharper scoring, not evidence of better final accuracy, faster convergence, better calibration, or robustness beyond this test.
- The [split audit](../results/distilled-slot-index/split-audit.json) found no exact overlap across splits after removing the filler suffix and canonicalizing token order within records and queries. Both saved checkpoints exactly reproduced their run's held-out metrics and streaming audit on reload.

## Interpretation and handoff

The prior answer-pair test had no direct slot supervision anywhere; here the dense teacher received it, and both students inherit its learned feature encoder. A higher pass rate is therefore evidence for the full staged pipeline on this task, not a controlled win over the old answer-only system or proof that KL replaces slot annotations. The within-pipeline comparison isolates the added KL term. Top-2 membership is non-differentiable; after warm-up, the answer loss differentiates only the mixing weights inside the two selected slots. Masking a dense tensor here does not implement sparse loading or an optimized kernel.

The causal interventions and short append-only stream audit test the *shadow sidecar*: its entries are appended after native RecGen accepts a group. Maximum batch-vs-stream logit difference was 5.73e-6 across student runs. The native F2 path does not consume the sidecar. There is no full-resolution token reread in this revision. A useful follow-up would include same-type distractors and changed role assignments, a teacher trained without gold slot labels, and a real fine-grained reread from selected blocks. Keep experiments opt-in.

Follow-up: [paired stress test with confusable slots](SLOT_INDEX_HARD_NEGATIVES.md).

## Reproduce

From the repository root with CPU PyTorch 2.10:

```bash
python experiments/kv_distilled_slot_index.py checkpoints/v08-B-7407.pt --save alice-1501.pt
python experiments/kv_distilled_slot_index.py checkpoints/v08-oz-B-7407.pt --save oz-1501.pt
python experiments/kv_distilled_slot_index.py checkpoints/v08-B-7407.pt --load checkpoints/distilled-slot-index/alice-1501.pt
python experiments/kv_distilled_slot_index.py checkpoints/v08-oz-B-7407.pt --load checkpoints/distilled-slot-index/oz-1501.pt
(cd checkpoints && sha256sum -c SHA256SUMS.txt)
```

[Training traces, per-seed metrics and checkpoint reloads](../results/distilled-slot-index/) · [Adapter checkpoints](../checkpoints/distilled-slot-index/)

Protocol SHA-256 before training: `a67e111710477561f66e41f44d5c907958c9342c2ef51486a5fe18c48fd09133`.
