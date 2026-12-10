# More training versus new data at fixed KV and reader size

[Protocol](ANCHOR_SUFFIX_SLOTS_EXPAND_PROTOCOL.md). Same named [C writer](V08_C_BASELINE.md), frozen backbone, address, inverse decoder architecture and blend. Existing is positional seed 1501 before continuation. Fixed-data and expanded 1501 use identical initialization and 1,100 extra updates; the second sees twice the source windows. Each fresh book has 192 cue-switch pairs and 576 negative controls.

| Book | Arm | Both exact | Alternate / zero exact pair | All letters | EOS | Next-char gain |
|---|---|---:|---:|---:|---:|---:|
| carol | prior | 64.1% | 0.0% / 0.0% | 76.8% | 94.0% | +0.1769 |
| carol | existing | 78.1% | 0.0% / 0.0% | 87.8% | 98.4% | +0.2038 |
| carol | fixed-data-1501 | 83.3% | 0.0% / 0.0% | 91.4% | 99.0% | +0.2152 |
| carol | expanded mean | 82.3% | 0.0% / 0.0% | 91.0% | 99.0% | +0.2137 |
| carol | 1501 | 83.9% | 0.0% / 0.0% | 91.7% | 99.0% | +0.2138 |
| carol | 1517 | 80.7% | 0.0% / 0.0% | 90.4% | 99.2% | +0.2121 |
| carol | 1531 | 82.3% | 0.0% / 0.0% | 90.9% | 99.0% | +0.2152 |
| anne | prior | 46.4% | 0.0% / 0.0% | 60.9% | 96.9% | +0.1339 |
| anne | existing | 64.6% | 0.0% / 0.0% | 78.4% | 99.5% | +0.1766 |
| anne | fixed-data-1501 | 72.9% | 0.0% / 0.0% | 84.1% | 100.0% | +0.1990 |
| anne | expanded mean | 73.1% | 0.0% / 0.0% | 83.9% | 99.6% | +0.1934 |
| anne | 1501 | 72.4% | 0.0% / 0.0% | 83.6% | 99.7% | +0.1973 |
| anne | 1517 | 73.4% | 0.0% / 0.0% | 84.1% | 99.5% | +0.1910 |
| anne | 1531 | 73.4% | 0.0% / 0.0% | 84.1% | 99.5% | +0.1917 |

**Precommitted 70% paired target: met**. The mean and the prespecified seed 1501 must meet it in both books. All paths left the no-evidence controls unchanged.

Raw reports: [prior](../results/anchor-suffix-slots-expand/prior.json), [existing](../results/anchor-suffix-slots-expand/existing.json), [fixed-data-1501](../results/anchor-suffix-slots-expand/fixed-data-1501.json), [1501](../results/anchor-suffix-slots-expand/1501.json), [1517](../results/anchor-suffix-slots-expand/1517.json), [1531](../results/anchor-suffix-slots-expand/1531.json).

## What this establishes

The same-data continuation alone improved paired full-value correctness from **78.1% to 83.3%** on A Christmas Carol and **64.6% to 72.9%** on Anne of Green Gables, using the same writer, readout size, original windows and objective. The expanded-data 1501 run gives **83.9% / 72.4%** at the same continuation steps. That extra-data difference is small and reverses direction between books; the data condition's three-seed mean is **82.3% / 73.1%**. In this controlled comparison, the evidence is for additional optimization of the reader, not a demonstrated advantage for increasing parameter count or doubling source windows. It does not establish that remaining errors cannot come from lossy KV representation.

This meets the prespecified **70%** research target in both new books. The 1,152 no-evidence rows keep the base prediction exact. All claims are for the explicit-query, full-value task, not unprompted natural semantic retrieval. C remains a writer-only baseline; this trained reader is separate, and B remains the default generator.

## Reuse the trained C reader

The [packed literal inverse](../checkpoints/v08-c-readers/literal-expanded-1501.pt) is the prespecified expanded-data seed 1501, not a seed selected by held results. It references the [unchanged spelling prior](../checkpoints/anchor-suffix-intermediate/parallel-expanded-1501.pt). The runner verifies that prior by hash and uses the named [C entry point](V08_C_BASELINE.md) for the frozen base. The packed reader exactly matched the trained parameter tensors; actual calls with C reproduced the stored decisions on 90 rows, including unchanged fallback outputs.

From the repository root using CPU PyTorch 2.10.0:

```bash
python experiments/kv_c_literal_reader.py \
  checkpoints/anchor-suffix-intermediate/parallel-expanded-1501.pt \
  checkpoints/v08-c-readers/literal-expanded-1501.pt history.txt \
  --query 'after <anchor> spell: <prefix>'
```

Replace the angle-bracket fields with the literal anchor and two or three observed starting letters. The history file contains the observed text without the query. The CLI appends the explicit syntax and operates on the normalized 192-character window. It reports whether the extra read applied, the selected slot, the candidate suffix and whether EOS was produced; it does not alter normal generation.
