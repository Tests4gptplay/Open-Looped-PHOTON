# B versus C, fixed two-pass Loop

[Protocol](BC_FIXED_LOOP_PROTOCOL.md). Shared 43,001-parameter start, identical ordered prompt and target bytes within each seed pair, 360 matched updates, no added reader. Changes to the writer only. Held predictions are generated from the model's own outputs, not gold continuations. Positive C gain means lower NLL with C.

| Fresh book | Initial first-character NLL B / C | Trained NLL B / C | C gain [paired 95% interval] | Mean free exact prefix (chars) B / C |
|---|---:|---:|---:|---:|
| war | 2.6032 / 2.6034 | 2.5160 / 2.5182 | -0.0022 [-0.0110, +0.0065] | 0.4333 / 0.4313 |
| kidnapped | 2.5149 / 2.5132 | 2.3724 / 2.3691 | +0.0033 [-0.0063, +0.0139] | 0.3958 / 0.4062 |

| Fresh book / assay | Both continuations exactly correct B / C | Both first chars correct B / C | Difference in paired evidence preference (C − B) |
|---|---:|---:|---:|
| war / remote | 0.0% / 0.0% | 0.0% / 0.0% | -0.0000 [-0.0001, +0.0000] |
| war / typed40 | 0.0% / 0.0% | 0.0% / 0.3% | -0.0001 [-0.0001, -0.0000] |
| war / typed64 | 0.0% / 0.0% | 0.0% / 0.0% | -0.0000 [-0.0001, +0.0000] |
| kidnapped / remote | 0.0% / 0.0% | 0.0% / 0.0% | -0.0001 [-0.0001, +0.0000] |
| kidnapped / typed40 | 0.0% / 0.0% | 0.0% / 0.3% | -0.0000 [-0.0001, -0.0000] |
| kidnapped / typed64 | 0.0% / 0.0% | 0.0% / 0.0% | -0.0001 [-0.0001, -0.0000] |

Natural remote replaces a preceding word without changing the final 32 characters. Typed tasks use held synthetic values and require a complete two-character code plus EOS. The evidence statistic averages the gain in log probability for the associated first character when its own preceding version is shown rather than its counterfactual; these are not exact reproduction rates.

| Typed holdout | Missing key first stop B / C | Irrelevant edit kept output identical B / C |
|---|---:|---:|
| war / typed40 | 0.0% / 0.0% | 100.0% / 85.1% |
| war / typed64 | 0.0% / 0.0% | 100.0% / 90.3% |
| kidnapped / typed40 | 0.0% / 0.0% | 100.0% / 84.7% |
| kidnapped / typed64 | 0.0% / 0.0% | 100.0% / 91.0% |

**Preregistered prose decision: no winner**. Aggregate mean training elapsed B/C 105.1s / 121.7s; jobs ran concurrently, not an isolated speed benchmark. No default change.

Intervals resample matched prompts after averaging across the same fixed seeds. Adjacent natural windows may overlap. The intervals are descriptive within these selected books, not a bound for all prose.

[Aggregate results](../results/bc-fixed-loop/summary.json) · [Unadapted B](../results/bc-fixed-loop/zero-B.json), [Unadapted C](../results/bc-fixed-loop/zero-C.json) · [B/7407](../results/bc-fixed-loop/B-7407.json), [B/7417](../results/bc-fixed-loop/B-7417.json), [B/7433](../results/bc-fixed-loop/B-7433.json), [C/7407](../results/bc-fixed-loop/C-7407.json), [C/7417](../results/bc-fixed-loop/C-7417.json), [C/7433](../results/bc-fixed-loop/C-7433.json).

## Interpretation

- **No natural end-to-end winner.** First-character NLL differences are only a few thousandths of a nat, have opposite directions across the two books after matched training, and the descriptive paired intervals span zero. The native writer B remains the default; this is not evidence it is inherently superior. Before adaptation the difference is also very small.
- **C write advantages do not reach autonomous generation in this recipe.** Both arms have zero exact both-sided completions in the natural and coded counterfactuals. C's occasional first-char changes and more frequent response changes to a decoy do not show selective use of the intended evidence. The coded primary query always targets the remote record and thus would not by itself establish arbitrary key selection even if it had succeeded. Failure at this budget does not refute the earlier exact-source writer advantage, because those experiments supplied or separately learned the readout.
- **Small observed inference cost on the controlled workload.** Reopened both archived seed-7407 models and reproduced all 160 War first-loss values exactly. Warm alternating measurements on one CPU thread, including the same real prefill, yield median B **4.424** and C **4.479** ms per generated character (~1.2% more in this small batch benchmark). Concurrent training durations are only diagnostic. [Timing and reload checks](../results/bc-fixed-loop/runtime.json). The C smoke output reproduced in a clean checkout aside from elapsed time.

Do not draw a Loop conclusion here. Before the four-arm ablation, use a separate recipe or capacity that demonstrates some reliable full-value use on held autonomous probes, then rerun matched B/C at the fixed depth. Otherwise a loop comparison at this retrieval floor will mostly measure whether it changes a failure mode, not how much useful memory it adds.

## Artifacts

The [trained B seed-7407](../checkpoints/bc-fixed-loop/B-7407.pt) and [trained C seed-7407](../checkpoints/bc-fixed-loop/C-7407.pt) are study artifacts, not replacements for the default or named unadapted C checkpoint. Re-run with CPU PyTorch 2.10.0 and the protocol's pinned files:

```bash
base=checkpoints/natural-top2-width/natural-top2-16-1501.pt
for arm in B C; do
  for seed in 7407 7417 7433; do
    python experiments/kv_bc_fixed_loop_continuation.py alice.txt dorian.txt war.txt kidnapped.txt "$base" \
      --arm "$arm" --seed "$seed" \
      --train-sha 38f36b510417177aa87a6a24c968e3ec63a447b7df36a9c1a7c5a3f2d9e51547 \
      --war-sha 8417469e3ab664749f7b36ebb85799075818207b0380b54c27d07d592a44117d \
      --kid-sha d57ef5be2a98ff2bbe3819abc84deeeea7f5f039a4b90fd358b2babb0f75588a
  done
done
```
