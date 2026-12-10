# Text C 0.6B: CPU context and batch extension

This matched diagnostic extends the [CPU scale pilot](C_TEXT_0P6B_CPU_PILOT_RESULTS.md)
without changing the model graph. It loads the independently trained Loop and
no-Loop step-20 FP32 checkpoints, plus their factored Adafactor optimizer and
random-number states, checks their SHA-256 hashes and data provenance, and then
performs real forward/backward/optimizer updates with the same learning rate
(0.002) and gradient clipping (2.0). This deliberately changes context and/or
batch size; it is **not** an exact replay of the original 32-token recipe.

Two separate continuations start from each step-20 checkpoint:

- **1 × 128:** 12 updates (steps 21–32), 127 scored tokens per step and 1,524 new
  scored tokens per arm.
- **2 × 64:** 4 updates (steps 21–24), 126 scored tokens per step and 504 new
  scored tokens per arm. This is a throughput contrast at nearly the same number
  of scored tokens per update, not a quality comparison with the 12-step run.
  Each minibatch includes one sampled window from each training book.

For each shape the arms share an identical sampling generator state and input
SHA-256 sequence. Each held book contributes eight fixed windows; within the
same shape the before/after windows and both arms match. The held windows are
not matched between shapes, and the two books are a small held sample. The
metric is natural-log cross entropy per non-initial token, not an accuracy or
language-capability score. Comparisons match new supervised tokens, not FLOPs.
The continuation does not write a new model checkpoint; the original backed-up
step-20 files remain unchanged.

## Reproduce

On the cloud Xeon CPU, the runs used Python, PyTorch 2.10.0+cpu and eight
intra-op / one inter-op threads. From the repository root:

```bash
python experiments/c_text_cpu_context_extension.py \
  --checkpoint /path/to/r0.pt --checkpoint-sha <checkpoint-sha256> \
  --tokenizer /path/to/tokenizer.json --train /path/to/11.txt /path/to/174.txt \
  --held /path/to/98.txt /path/to/74.txt --context 128 --batch 1 --steps 12 \
  --threads 8 --out r0-c128b1.json
```

The current known-good input checkpoint SHA-256 values are
`f107b04b2d8808ed250fbb4894580b474990a8833e4995bcc7043be75087b70a`
(no extra refinement) and
`517d9c0b048c158946347eaa2a3a92a0e2e8f2b4b15a449893b5e28810ec8d93`
(two refinements). Match hashes to files before loading. The supplied
script consumes weights only with restricted deserialization, and mmap loads
the trusted project's checkpoint without a second full parameter allocation.
Step timing excludes loading/hashing, evaluation and data sampling. Warm
medians exclude step 21. Peak process RSS includes train/eval and private
mmap pages, not the whole machine. Backups were being prepared in parallel on
the same machine, so timing is indicative, not an isolated hardware benchmark.

## Results

| Batch × context | Extra refinements | Updates | Warm median step | Scored tok/s | Peak RSS | Held NLL: A Tale of Two Cities | Held NLL: Tom Sawyer |
|---|---:|---:|---:|---:|---:|---|---|
| 1 × 128 | 0 | 12 | 4.494 s | 28.26 | 6.38 GiB | 10.6710 → 9.8596 | 10.9889 → 10.0894 |
| 1 × 128 | 2 | 12 | 5.282 s | 24.04 | 6.85 GiB | 10.6500 → 9.8250 | 10.9826 → 10.0863 |
| 2 × 64 | 0 | 4 | 4.750 s | 26.53 | 6.36 GiB | 10.5502 → 10.0977 | 10.9406 → 10.4416 |
| 2 × 64 | 2 | 4 | 5.824 s | 21.63 | 6.84 GiB | 10.5433 → 10.0931 | 10.8736 → 10.3776 |

The 1 × 128 run scored 3.08× (no extra refinements) and 3.17× (two extra refinements) as many training tokens per second as the original 1 × 32 pilot. That is a rough cross-run comparison, not a controlled shape-only comparison: the earlier pilot trained from fresh initialization, and hardware load was not held fixed. Within this extension, use the 1 × 128 and 2 × 64 results to weigh contiguous context against batch shape; the 2 × 64 timing is based on just three warmed steps.

The machine-readable traces and per-book scores are in [results/c-text-cpu-context-extension/](../results/c-text-cpu-context-extension/). The tiny corpus and budget do not support a Loop quality verdict. A next run should freeze a much larger training split, use disjoint held sources, retain periodic resumable checkpoints, and compare the same training-token budgets as well as equal compute.
