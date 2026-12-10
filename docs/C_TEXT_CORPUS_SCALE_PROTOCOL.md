# Text C 0.6B: expanded, book-disjoint CPU continuation

The first run resumes both previously trained FP32 C step-20 checkpoints
(Adafactor optimizer and Torch RNG included) without changing their architecture,
refinement depth (0 or 2), parameter count (604,438,528), tokenizer, LR (0.002),
gradient clipping (2), or hardware. Each update is 1 × 128 at 8 CPU threads.
The source weights are retained. This exploratory run does not write new weights.

The frozen [manifest](../results/c-text-corpus-scale/manifest.json) identifies **17
training books from 16 authors** (3,210,889 tokens) and **four held-out books from
four different authors** (637,757 tokens), with exact byte and token hashes.
Use the linked Project Gutenberg source bytes plus the pinned tokenizer.
Whole books, not fractions of books, are separated. The script checks authors,
measures distinct source hashes, and rejects exact selected-window train/held
overlap. That does not rule out every possible textual borrowing or near duplicate.

25,078 non-overlapping full windows are available after per-book tokenization.
This first pilot consumes 256 distinct shuffled windows per arm, or **32,512
scored training tokens**. Availability is not exposure: consuming every candidate
window would take about 32–38 hours **per arm** at the previous measured warm
rate (24–28 scored tokens/s), before evaluation or startup. The freeze command
preselects the same ordered window hashes for both arms, without replacement.
Held evaluation uses 16 disjoint frozen windows per held book, unchanged over time.

## Decision criteria

Observe paired changes relative to each arm's own step-20 evaluation, as the
two starting checkpoints differ. Report equal-token comparisons at updates
16/32/64/96/128/192/256 and active train seconds separately; this is not a
FLOP-matched experiment. Report the four book-level effects, not just a pooled
average. Treat an equal-token result as a candidate signal only if a
>=0.03 nats/token mean change difference has the same direction in at least
three books, its paired-window interval excludes zero, and that direction
recurs at two consecutive milestones. The interval conditions on these four
books and this one seed; an independent seed and equal-compute confirmation
are still required before calling it an architecture advantage.

Track actual throughput, peak RSS and non-finite loss or gradients. Larger corpus
alone does not increase per-update memory at a fixed shape. Separate resource
pressure (wall time, throughput, memory) from saturation (held loss plateaus or
widens across multiple milestones). If no repeatable effect is observed,
expand the **consumed** budget, not just available corpus size, and check
checkpoint storage and time before the next phase; do not infer a winner.

## Reproduce

Run `experiments/c_text_corpus_scale.py freeze` with the sources named by their
Gutenberg IDs (`<id>.txt`), pinned `tokenizer.json`, and
`configs/c_text_0p6b_geometry.json`. It writes the manifest. Both arms must use the same manifest bytes. Use `run --refinements 0|2 --checkpoint ... --out ...`
with the corresponding source arm, corpus and manifest. Compare the two JSON reports
using `experiments/compare_c_text_corpus_scale.py r0.json r2.json`.
