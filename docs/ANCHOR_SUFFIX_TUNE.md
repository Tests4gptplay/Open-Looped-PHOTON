# Whole-suffix training at the existing large size

[Protocol](ANCHOR_SUFFIX_TUNE_PROTOCOL.md). Same 43,001-parameter frozen accepted-blend writer, explicit index, and 85,255-parameter head architecture. Only head weights were fine-tuned. Each unseen book has 192 cue-switch pairs (384 positive predictions) and 576 missing/conflicting/no-request controls. Exact means every held suffix character and its end marker. No forced answer characters at inference.

| Held book | Readout | Address pair | Exact both sides | Alternate / zero pair | Next-char gain | Negatives unchanged |
|---|---|---:|---:|---:|---:|---:|
| frankenstein | old | 100.0% | 9.9% | 0.0% / 0.5% | +0.0476 | 100.0% |
| frankenstein | tuned mean | 100.0% | 47.6% | 0.0% / 0.2% | +0.1206 | 100.0% |
| frankenstein | tuned seed 1501 | 100.0% | 45.3% | 0.0% / 0.5% | +0.1220 | 100.0% |
| sherlock | old | 100.0% | 9.4% | 0.0% / 1.0% | +0.0408 | 100.0% |
| sherlock | tuned mean | 100.0% | 46.5% | 0.2% / 0.3% | +0.1047 | 100.0% |
| sherlock | tuned seed 1501 | 100.0% | 44.8% | 0.0% / 1.0% | +0.1042 | 100.0% |

| Held book | Readout | First letter | All letters ignoring EOS | EOS in right place | Letters right, EOS wrong | Letters wrong, EOS right | Both wrong |
|---|---|---:|---:|---:|---:|---:|---:|
| frankenstein | old | 47.9% | 36.2% | 91.9% | 1.3% | 57.0% | 6.8% |
| frankenstein | tuned mean | 76.5% | 64.1% | 96.4% | 1.0% | 33.2% | 2.7% |
| frankenstein | tuned seed 1501 | 76.0% | 62.8% | 97.1% | 1.0% | 35.4% | 1.8% |
| sherlock | old | 48.7% | 34.4% | 93.2% | 1.0% | 59.9% | 5.7% |
| sherlock | tuned mean | 75.4% | 63.9% | 95.7% | 1.5% | 33.3% | 2.8% |
| sherlock | tuned seed 1501 | 73.4% | 62.5% | 95.6% | 1.3% | 34.4% | 3.1% |

**Fixed promotion test: pass.** Aggregate passes and predesignated seed 1501 passes. Other seeds are not available for post-hoc replacement.

Raw: [old](../results/anchor-suffix-tune/old.json), [1501](../results/anchor-suffix-tune/seed-1501.json), [1517](../results/anchor-suffix-tune/seed-1517.json), [1531](../results/anchor-suffix-tune/seed-1531.json). [By-seed decisions and letter-position diagnostics](../results/anchor-suffix-tune/summary.json).

## Retained as an intermediate, not promoted

The original error was chiefly spelling, not stopping: the old head often placed EOS correctly while one or more suffix letters were wrong. The new objective substantially improves the complete suffix, and the stricter same-offset audit changes **only** the two recorded K/V values, holding all observed query/offset features fixed. Exact behavior on both swaps improves from 10.9% to 58.7% on 46 valid Frankenstein pairs and from 7.9% to 55.3% on 38 valid Sherlock pairs. Those are selected audit subsets, not whole-book success rates. [Payload audit](../results/anchor-suffix-tune/payload-audit.json).

Although the candidate met the original numerical gate, the owner judged 46–48% paired exact too low. Keep the [seed-1501 readout](../checkpoints/anchor-suffix-intermediate/suffix-1501.pt) as an intermediate training checkpoint only. Do not promote it to the opt-in or default. The next stage addresses the remaining later-letter and word-boundary errors and must be evaluated on new books. The archived JSON writer only corrects its line terminator; no numeric result was changed.
