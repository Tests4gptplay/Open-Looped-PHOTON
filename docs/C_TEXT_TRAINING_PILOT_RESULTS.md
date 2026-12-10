# Text C: CPU training, restart, and matched Loop pilot

[Frozen protocol](C_TEXT_TRAINING_PILOT_PROTOCOL.md), commit b89eeec. All four runs had 221,952 parameters and used 273,600 supervised UTF-8 bytes over 240 steps. The benchmark inputs and timestep counts are matched, not the compute budgets.

| Seed | Extra refinements | Held NLL: Tale of Two Cities | Held NLL: Tom Sawyer |
|---:|---:|---:|---:|
| 14017 | 0 | 5.5587 → 2.1758 | 5.5512 → 2.2092 |
| 14017 | 2 | 5.5603 → 2.1683 | 5.5525 → 2.1937 |
| 14051 | 0 | 5.5345 → 2.1491 | 5.5379 → 2.2065 |
| 14051 | 2 | 5.5320 → 2.1729 | 5.5355 → 2.2295 |

All arms cleared the training-readiness check. With two refinements, stopping seed 14017 at step 120 and resuming in another process to 240 exactly reproduced every parameter tensor, optimizer tensor, RNG state, train trace and held score.

### With Loop versus without Loop

Independent paired held windows; negative Loop minus no-Loop NLL favors Loop. Intervals resample windows conditional on each pair of checkpoints, not training seeds.

| Seed | Book | Loop minus no-Loop (95% interval), nats/byte | No-Loop NLL | Loop NLL |
|---:|---|---|---:|---:|
| 14017 | Tom Sawyer | −0.0056 [−0.0177, +0.0056] | 2.1848 | 2.1792 |
| 14017 | Tale of Two Cities | −0.0139 [−0.0214, −0.0058] | 2.1723 | 2.1585 |
| 14051 | Tom Sawyer | +0.0425 [+0.0304, +0.0540] | 2.1663 | 2.2088 |
| 14051 | Tale of Two Cities | +0.0343 [+0.0238, +0.0449] | 2.1475 | 2.1818 |

Loop improves both books in one seed and worsens both in the other. Turning Loop off only at inference on the Loop-trained checkpoint increases NLL in every panel, but is not evidence that it beats an independently trained no-Loop model. Synthetic source-edit paired exact remains 0%; the ordinary native greedily generated tokens had no argmax disagreement with causal batch replay.

At 128 input bytes, all arms use 8,192 persistent K/V bytes in 32 committed groups. Warm sequential batch-one CPU tests show 825–915 bytes/s steady decode without Loop and 460–504 with Loop; TTFT is 3.13–3.43 ms vs 3.74–3.79 ms. These are descriptive CPU traces, not estimates for GPU, 0.6B, equal-FLOP training or OpenPHOTON. The report measures tensor K/V storage, not peak process memory.

### Large target

The actual TextC module constructed on the meta device has 604,438,528 unique parameters and produced a [1,17,151936] meta logits shape. The actual pinned Qwen tokenizer also ran finite forward/backward with a separate small-width token model on CPU. No GPU was available, so no actual 0.6B weights were trained. See the [GPU pilot runbook](C_TEXT_GPU_PILOT_RUNBOOK.md).

[Machine-readable metrics](../results/c-text-training-pilot) include initial/final training loss, raw paired benchmark windows, generated sequences, native cache/timing, the exact resume proof, and both large-target and token-evaluator checks. The original character model and marked retrieval defaults are unchanged.
