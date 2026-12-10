# Same weights, different feedback depths: early Text C

This is a descriptive probe using one step-20, Loop-2-trained 0.6B checkpoint
and the same frozen 8,128 scored tokens from four held-out books as the
[expanded-corpus trial](C_TEXT_CORPUS_SCALE_RESULTS.md). No new training or
weight changes occurred. Text was teacher-forced, not sampled autoregressively.
Per-book Loop-2 loss reproduced the start-of-run loss within 0.000002 nats/token.

| Extra feedback rounds | Top-1 correct | Mean NLL (lower is better) |
|---:|---:|---:|
| 0 | 414 / 8,128 | 10.79306 |
| 1 | 421 / 8,128 | 10.81588 |
| 2 | 419 / 8,128 | 10.82580 |

Adding both rounds corrected 8 predictions and broke 3 correct predictions.
The second round alone corrected none and broke 2. Mean NLL increased with
each additional round in all four books. In the 7,706 positions that were
wrong both at depth 0 and depth 2, assigned true-token log-probability fell
by 0.01638 nats on average, but the log-probability of the (wrong) top
prediction **also fell**, by 0.32005 nats. Thus the observed degradation
is lower probability assigned to the true token, not greater confidence
in the top wrong answer. Top-1 accuracy did not decline from 0 to 2.
The second round and the overall distribution are different measurements.

The depths were evaluated on weights trained at depth 2, so this is an
inference-depth intervention, not a training-architecture verdict. Maturity
dependence remains untested. Repeat on early and later checkpoints from a
single training trajectory, with more than one seed, before concluding that
the base model has to reach a particular accuracy to benefit from feedback.

The next exposure tier is 1,024 windows (130,048 scored tokens per arm)
with the exact first 256 windows preserved and the same frozen holdout.
It has not yet been launched. The previous 256-step run did not retain
new weights. Start from step 20 and verify lossless checkpoint + optimizer +
RNG + exact sample cursor round-trip before committing to the longer run.
On the tested workspace 4.1 GiB was free once the probe cleaned its staged
file; the previous single combined compressed backup alone was 4.49 GB,
and one uncompressed input took 2.42 GB. Use a separate durable checkpoint
volume or safely free enough space before this run. Do not remove the
only working base archive. At the measured rates this tier is roughly
2.7 active CPU hours for both arms combined, not counting evaluation/setup.

[Raw results](../results/c-text-corpus-scale/depth-probe-step20.json).
Reproduce with `experiments/c_text_depth_probe.py --checkpoint PATH --manifest
PATH --data DIR --out PATH`, using the original checkpoint and pinned corpus.
The model checkpoint is not in the public repository.
