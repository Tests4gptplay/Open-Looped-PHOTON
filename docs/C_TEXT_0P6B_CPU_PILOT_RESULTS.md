# Text C: actual 0.6B CPU training feasibility

The **604,438,528-parameter** TextC ran FP32 forward, backward and full-parameter optimizer
updates on the cloud's Intel Xeon Platinum 8573C (8 PyTorch threads; about 9.7 GiB
visible RAM, no swap). Implementation base: `6d8080e69fe66585d92674f49f40d1084f5147d3`.
Neither arm loaded pretrained weights. The official, pinned Qwen tokenizer was used for both; its
digest and corpus digests are in the machine-readable logs.

## Matched CPU experiment

Identical seed (14017), 20 input windows in identical order verified by SHA-256, batch 1,
32 tokens per window, 620 scored training tokens per arm, LR 0.002, PyTorch 2.10.0+cpu.
The standalone CPU entry point uses factorized Adafactor (FP32; `foreach=False`) rather
than the GPU runbook's AdamW. The diagnostic does not change the model geometry or defaults.
Each held book contributes eight fixed windows, 248 scored tokens; no held inputs enter updates.
Step times exclude initialization, evaluation and checkpoint I/O. Peak RSS is the training
process high-water mark before saving, not total host use.

| Extra refinements | Held NLL: A Tale of Two Cities | Held NLL: Tom Sawyer | Median warmed step | Scored tokens/s | Peak process RSS |
|---:|---:|---:|---:|---:|---:|
| 0 | 12.1484 → 10.7156 | 12.1368 → 10.7790 | 3.382 s | 9.17 | 5.90 GiB |
| 2 | 12.1426 → 10.6669 | 12.1150 → 10.7358 | 4.083 s | 7.59 | 6.13 GiB |

Both saved step-20 checkpoints were loaded in a fresh process, reproduced their held
scores exactly, and completed one further update (step 21, not saved). This is a
restart smoke test, not a proof of equality to an uninterrupted 21-step run.

## What each Loop round changed

For the same step-20 checkpoint trained with two refinements, replay the exact same held
windows at 0, 1 and 2. A flip is a change in top-1 next-token correctness; mean NLL
also records score changes that do not flip the top token. 248 tokens per book.

| Book | Refinement transition | Wrong → correct | Correct → wrong | Mean NLL change |
|---|---:|---:|---:|---:|
| A Tale of Two Cities | 0 → 1 | 0 | 1 | -0.00574 |
| A Tale of Two Cities | 1 → 2 | 0 | 0 | +0.01044 |
| Tom Sawyer | 0 → 1 | 0 | 0 | -0.01490 |
| Tom Sawyer | 1 → 2 | 0 | 0 | +0.00731 |

These diagnostics are not a language-capability ranking. The sample and training budget
are tiny, one initialization was used, and the arms match scored tokens but not compute.
No external OpenPHOTON comparison was run. For a substantive CPU run, first measure
throughput and memory at a larger context or batch to amortize optimizer work and fix
the matched-token and matched-compute budgets before expanding training.

See [the CPU entry point](../experiments/c_text_cpu_scale_pilot.py), [reload and per-round check](../experiments/check_c_text_cpu_scale.py),
and [per-step and restore results](../results/c-text-cpu-scale-pilot).
