# Text C 0.6B: expanded-corpus CPU results

Both arms completed 256 updates (32,512 scored tokens per arm) in the same
order from distinct step-20 checkpoints of the same architecture and seed.
The split, hashes and decision rules were fixed in the
[protocol](C_TEXT_CORPUS_SCALE_PROTOCOL.md). This is about 1.02% of the usable
training-window token pool, not an epoch.

| Updates | No Loop held NLL | Loop-2 held NLL | Loop minus no-Loop, adjusted for starting NLL |
|---:|---:|---:|---:|
| 0 | 10.83313 | 10.82581 | 0 |
| 16 | 9.83450 | 9.88281 | +0.0556 |
| 32 | 9.31212 | 9.32729 | +0.0225 |
| 64 | 8.44077 | 8.49343 | +0.0600 |
| 96 | 7.92956 | 7.97801 | +0.0558 |
| 128 | 7.78441 | 7.75735 | -0.0197 |
| 192 | 7.62422 | 7.60066 | -0.0162 |
| 256 | 7.53926 | 7.53355 | +0.0016 |

Units are natural-log loss per token, lower is better. The exploratory
criterion briefly favored no Loop at consecutive milestones 64 and 96,
but the effect did not persist. At the endpoint, the conditional paired
window interval was **[-0.0074, +0.0111]** nats/token and the per-book
adjusted diffs were +0.0073 (Dickens), +0.0103 (Twain), -0.0169 (Shelley),
+0.0057 (Brontë). These four books and one initialization cannot establish
architecture equivalence or rule out gains later. Both held averages were
still improving; no sustained plateau or nonfinite step was observed.

| CPU cost | No Loop | Loop-2 |
|---|---:|---:|
| Active training seconds (excludes evaluation and setup) | 1,081.12 | 1,356.11 |
| Scored training tokens / active second | 30.07 | 23.97 |
| Peak process RSS (GiB) | 6.39 | 6.87 |

Loop-2 used **25.4% more active CPU time** for the same tokens. This is not
a matched-FLOP comparison. At measured active throughput one complete pass
of the available windows would take about 29.4 and 36.9 active hours per
arm, respectively, plus evaluation and setup; this is an extrapolation,
not an observed pass.

Next, separate the effect of executing feedback from the effect of training
two weights differently: evaluate 0/1/2 passes on the *same* checkpoint and
fixed withheld windows, reporting right→wrong and wrong→right transitions,
and change in the assigned probability of the true token. Repeat on older
and better-trained checkpoints before interpreting any change as a function
of base-model maturity. To extend the exposure study, first provision and
verify durable full model+optimizer+RNG checkpoints for both arms. This pilot
did not write new weights, so the step-256 weights cannot be resumed or
directly used for the paired-depth diagnostic.

Raw runs: [no Loop](../results/c-text-corpus-scale/r0.json),
[Loop-2](../results/c-text-corpus-scale/r2.json),
[comparison and conditional intervals](../results/c-text-corpus-scale/comparison.json).
