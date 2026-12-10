# B/C matched readout continuation: 1,100 versus 3,300 updates

[Frozen continuation protocol](BC_MATCHED_READER_EXTENSION_PROTOCOL.md). See the [original readout comparison and same-weight write isolation](BC_MATCHED_READER_RESULTS.md). This uses 1,536 fixed training prompts and changes only the number of consecutive optimizer updates. For all six runs the first 1,100 steps exactly reproduced the original reader tensors. Scores are averages over three paired fixed seeds on new books; the candidate rule was unchanged.

- **1100 steps:** no arm passed the 40-character two-slot full-generation gate.
- **3300 steps:** C passed the 40-character two-slot full-generation gate.
## Exact recovery and controls

Each book and width includes 128 families. “Joint” means the full three-character value and period are correct on the original, all three separate one-field edits and the changed query. “Missing” requires reporting null and emitting a period as the first generated character; both constituent metrics remain in the raw summary. B/C were compared over the same paired families. Width 64 was not used for the gate.

| Book | Width | Steps | Writer | Correct slot | Exact | Joint | Missing null / stop | Decoy retention among correct |
|---|---:|---:|---|---:|---:|---:|---|---:|
| Crime and Punishment | 40 | 1100 | B | 56.5% | 2.9% | 0.0% | 10.2% / 10.2% | 100.0% |
| Crime and Punishment | 40 | 1100 | C | 100.0% | 60.9% | 38.0% | 86.2% / 86.2% | 99.6% |
| Crime and Punishment | 40 | 3300 | B | 68.5% | 6.8% | 0.0% | 15.6% / 15.6% | 96.3% |
| Crime and Punishment | 40 | 3300 | C | 100.0% | 99.7% | 99.7% | 99.2% / 99.2% | 100.0% |
| Crime and Punishment | 64 | 1100 | B | 43.5% | 3.1% | 0.0% | 6.0% / 6.0% | 93.3% |
| Crime and Punishment | 64 | 1100 | C | 99.0% | 56.0% | 37.0% | 72.7% / 72.7% | 100.0% |
| Crime and Punishment | 64 | 3300 | B | 52.9% | 5.2% | 0.0% | 10.7% / 10.7% | 100.0% |
| Crime and Punishment | 64 | 3300 | C | 99.7% | 99.2% | 98.7% | 95.3% / 95.3% | 100.0% |
| War and Peace | 40 | 1100 | B | 54.9% | 3.9% | 0.0% | 8.3% / 8.3% | 100.0% |
| War and Peace | 40 | 1100 | C | 99.7% | 59.6% | 37.5% | 82.0% / 82.0% | 100.0% |
| War and Peace | 40 | 3300 | B | 61.7% | 5.5% | 0.0% | 15.4% / 15.4% | 100.0% |
| War and Peace | 40 | 3300 | C | 100.0% | 99.7% | 99.7% | 97.7% / 97.7% | 100.0% |
| War and Peace | 64 | 1100 | B | 40.1% | 3.4% | 0.0% | 6.0% / 6.0% | 91.7% |
| War and Peace | 64 | 1100 | C | 99.5% | 59.6% | 37.2% | 75.0% / 75.0% | 100.0% |
| War and Peace | 64 | 3300 | B | 49.7% | 3.6% | 0.0% | 9.4% / 9.4% | 62.5% |
| War and Peace | 64 | 3300 | C | 100.0% | 99.7% | 99.0% | 97.1% / 97.1% | 100.0% |

### Per-seed joint and C−B interval at 40 characters

- **Crime and Punishment, 1100:** B: 0.0%, 0.0%, 0.0%; C: 14.1%, 0.0%, 100.0%; C−B +38.0 percentage points, paired 95% interval [+36.2, +40.1].
- **Crime and Punishment, 3300:** B: 0.0%, 0.0%, 0.0%; C: 99.2%, 100.0%, 100.0%; C−B +99.7 percentage points, paired 95% interval [+99.2, +100.0].
- **War and Peace, 1100:** B: 0.0%, 0.0%, 0.0%; C: 12.5%, 0.0%, 100.0%; C−B +37.5 percentage points, paired 95% interval [+35.7, +39.6].
- **War and Peace, 3300:** B: 0.0%, 0.0%, 0.0%; C: 99.2%, 100.0%, 100.0%; C−B +99.7 percentage points, paired 95% interval [+99.2, +100.0].
Comparisons are conditional on these fixed training seeds; they do not establish seed-population uncertainty or natural-language gains. Joint accuracy, route accuracy, absence and the narrow one-value-slot result are separate endpoints. No writer, native generator, or published default was changed.

A data audit reproduced each ordered sample digest and all held fixture digests and found zero exact rendered prompt overlap. Raw output and diagnostics are archived in `results/bc-matched-reader-extension/run-rows.tar.gz`; regenerate the summary using the extension script's `--aggregate`. Checkpoints are experimental. Both earlier and extended checkpoints re-used their respective frozen parents and exact observed input, not an externally supplied address or a teacher-forced answer.

| Extended checkpoint | SHA-256 |
|---|---|
| `B-8441.extended.pt` | `9fe03778f0385ea7e5e4b68055cdd0001c8e84d92b765a3cf6b06d212853e72a` |
| `B-8461.extended.pt` | `c648f230d84f4e7087ac836a334ec3a0d38b2938cf5eecc26c535a84a965de85` |
| `B-8489.extended.pt` | `d377964f1ecf5583babd53690155a35df3652df7536846868effc1d6e25b4f8c` |
| `C-8441.extended.pt` | `8c9ead0bab143121243a1707979138b15a4b34c11bf8ebad1f875a7761338722` |
| `C-8461.extended.pt` | `022ccef7268c8d99c5639cef385278e12ac132f86c049e5db6983123ecdf8676` |
| `C-8489.extended.pt` | `01e5e092f6aa8c02da425b6eddacac60757e41ff9f5393fbbdddaea76c498b98` |
