# Text-only C 0.6B training target and native Loop comparisons

**Scope decision:** train a real approximately 0.6B-parameter, text-in/text-out C model before presenting an output or performance comparison against [OpenPHOTON](https://github.com/nj-1015/OpenPHOTON/tree/30dd1651ff537374c841f1f5f6f902061d14d91c). This line adds no vision tower, audio encoder, or modality adapter. The current character prototypes and their readouts do not qualify.

## Parameter budget (verified tensor geometry, not a checkpoint)

The [candidate geometry](../configs/c_text_0p6b_geometry.json) has **604,438,528 unique parameters**: four 7-layer stages, two chunkers and two converters, one tied vocabulary/output matrix, and shared stage weights for recurring passes. The sizing script counts physical parameter tensors once, including the shared embedding, and can validate tensor counts on PyTorch's meta device without allocating weight storage. It does not implement a runnable forward or train a weight. Keep C's accepted-write semantics and treat immutable committed KV as an invariant rather than importing an arbitrary incompatible writer.

For fair token accounting, the proposed comparison uses the same [Qwen3-0.6B text tokenizer and reference geometry](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/config.json), pinned to that revision. The candidate is an independent architecture, not a released Alibaba model. A teacher checkpoint or transferred parameters must be attributed and versioned separately. Use the same initialization/teacher revision and teacher targets for our controlled training arms; do not hide any pretrained information or a data-budget difference.

## What counts as training at this scale

1. Implement the target text graph, common tokenizer and data pipeline; verify next-token causal indexing, complete-accepted-group commits, replay when token boundaries shift, no speculative cache writes, and an independent forward/reference agreement wherever intended. Give the same tests to both Loop arms.
2. On a GPU-equipped training runtime, record dtype, context, batch, effective token budget, activations and memory before a real pilot. Verify finite gradients, decreasing held next-token cross-entropy, reproducible resume, and a reloadable real checkpoint. All weight groups updated or deliberately frozen must be listed. The estimate for parameters alone is 1.21 GB in BF16; an illustrative AdamW parameter/gradient/master/moment configuration is 9.67 GB before activations, temporary allocations or any teacher. These are storage estimates, not a GPU recommendation or a verified training memory footprint.
3. Train both arms on the same registered text corpus, tokenizer, sequence packing and holdout splits. Align initial teacher, data order, seed and context schedule; choose checkpoints by the predeclared rule on development only. Report training tokens, total compute and whether teacher targets are cached. A configuration file, random weights or a few smoke updates do not count as achieving the 0.6B training target. The available CPU runtime used for the character prototypes has no verified GPU path; the 0.6B train has not been launched.

## Comparisons required

| Arm | Change | Question answered |
|---|---|---|
| C-0.6B no-Loop | Same four stages and C write rule; one ordinary hierarchical forward, **zero recurrent refinements** | What the architecture can do before extra reasoning passes |
| C-0.6B Loop | Same parameter tensors/shape at initialization, adds recurrent refinement using shared weights | Whether recurrent refinement improves quality, and what it costs |
| OpenPHOTON | Its pinned genuine checkpoint, or clearly labeled faithful reproduction if upstream weights cannot be obtained | Whether the two trained approximately 0.6B text architectures differ on the same harness |
| Qwen3-0.6B teacher | Pinned stock text teacher under the same evaluation | Anchor for quality and teacher-gap calibration |

Run independently trained Loop/no-Loop pairs with identical data and optimizer rules. Include both an **equal-training-token** comparison and a **matched-training-compute** comparison or measured learning curves bracketed by the same compute. For the Loop checkpoint, sweeping inference-only refinement counts measures marginal inference quality/cost; it is not a substitute for the independently trained no-Loop control. Log every executed pass and test that disabling Loop retains the standard hierarchy rather than disabling a writer or decoder.

Freeze exact held prompts, tokenizer and scoring code before comparison. Keep the same input lengths, output token cap, hardware, dtype, batching, warmup and sampling settings. Measure:

- **Output quality:** held text token NLL / perplexity, free-running continuation, and long-context controlled source-change exactness, distractor and missing-answer tests. Include teacher-relative quality on the identical texts. Flashier samples and the current oracle name test are not evidence of better language output.
- **Output performance:** TTFT including prefill, steady decode tokens/s, end-to-end latency, actual persistent growing KV bytes and total peak memory. Report by length and batch; audit implementation overhead separately. Compare quality at equal inference budget and inference cost at equal quality where possible. More quality at higher cost is a trade-off, not an efficiency win.

[Reference availability and upstream caveats](OPENPHOTON_COMPARISON_PLAN.md). Do not claim a head-to-head result before both real checkpoints and the shared harness are available.
