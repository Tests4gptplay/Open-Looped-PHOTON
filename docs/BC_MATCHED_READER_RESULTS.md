# B/C with matched retrieval and value heads

[Preregistered protocol](BC_MATCHED_READER_PROTOCOL.md) committed as `e25057beccced1e4698efab231c41e6bc6546569`. This compares frozen adapted B/C parents and a new learned readout, **not** the native autoregressive generator or natural-text capability.

- **Two-slot complete generation:** Neither met the full candidate gate at 40 characters. The winner gate is not an equivalence test. A gap can be real but still lack the required final absolute performance or controls.
- **Boundary character, one value slot:** C met the boundary-specific gate on both books. The router still searches two-slot pairs; this is not an entire one-slot reader.
- **Isolated write, same tensors:** changing the committed boundary character modified the first record slot in 0/128 B cases and 128/128 C cases; all preceding slots were bit-identical. This isolates the write rule from different learned parent weights.

## Held scores

Every entry averages the same three seeds. Each book/length has 128 paired families. Near/far remain separate in the raw summary; they are equally weighted here.

| Book | Width | Arm | Correct route | Exact | All edits + key flip | Diagnostic right-pair joint | Wrong-pair exact | Missing null / stop | Correct retained after decoy edit | Routed one-slot boundary pair |
|---|---:|---|---:|---:|---:|---:|---:|---|---:|---:|
| War of the Worlds (dev) | 40 | B | 55.7% | 3.4% | 0.0% | 0.0% | 2.9% | 13.5% / 13.5% | 85.0% | 0.0% |
| War of the Worlds (dev) | 40 | C | 99.7% | 58.9% | 36.5% | 36.5% | 0.5% | 83.1% / 83.1% | 100.0% | 99.2% |
| War of the Worlds (dev) | 64 | B | 39.8% | 1.3% | 0.0% | 0.0% | 3.6% | 5.5% / 5.5% | 66.7% | 0.0% |
| War of the Worlds (dev) | 64 | C | 99.2% | 61.7% | 38.5% | 38.8% | 0.5% | 73.7% / 73.7% | 100.0% | 99.2% |
| Great Expectations | 40 | B | 54.7% | 3.1% | 0.0% | 0.0% | 3.1% | 10.9% / 10.9% | 100.0% | 0.0% |
| Great Expectations | 40 | C | 99.7% | 57.6% | 38.0% | 38.0% | 0.3% | 85.4% / 85.4% | 100.0% | 99.5% |
| Great Expectations | 64 | B | 41.9% | 2.6% | 0.0% | 0.0% | 1.6% | 6.0% / 6.0% | 100.0% | 0.0% |
| Great Expectations | 64 | C | 99.0% | 57.6% | 37.5% | 38.3% | 1.3% | 72.7% / 72.7% | 100.0% | 98.2% |
| Around the World in Eighty Days | 40 | B | 58.1% | 3.6% | 0.0% | 0.0% | 2.3% | 12.0% / 12.0% | 100.0% | 0.0% |
| Around the World in Eighty Days | 40 | C | 99.7% | 63.0% | 38.8% | 38.8% | 0.5% | 81.2% / 81.2% | 100.0% | 99.7% |
| Around the World in Eighty Days | 64 | B | 39.6% | 3.4% | 0.0% | 0.0% | 2.3% | 5.7% / 5.7% | 66.7% | 0.0% |
| Around the World in Eighty Days | 64 | C | 99.7% | 57.6% | 37.5% | 37.8% | 0.8% | 76.8% / 76.8% | 100.0% | 98.4% |

### Paired difference (C minus B)

95% paired fixture bootstrap, conditional on the fixed seeds. All three seed differences are in the summary.

| Book | Width | Two-slot full joint | One-slot routed boundary |
|---|---:|---|---|
| War of the Worlds (dev) | 40 | +36.5 pp [+34.9, +38.3] | +99.2 pp [+98.2, +100.0] |
| War of the Worlds (dev) | 64 | +38.5 pp [+36.5, +40.6] | +99.2 pp [+98.2, +100.0] |
| Great Expectations | 40 | +38.0 pp [+36.2, +40.1] | +99.5 pp [+98.7, +100.0] |
| Great Expectations | 64 | +37.5 pp [+35.7, +39.6] | +98.2 pp [+96.9, +99.5] |
| Around the World in Eighty Days | 40 | +38.8 pp [+36.7, +40.9] | +99.7 pp [+99.2, +100.0] |
| Around the World in Eighty Days | 64 | +37.5 pp [+35.7, +39.6] | +98.4 pp [+97.1, +99.5] |

### Separating addressing and value retention

- **Great Expectations:** B vs C correct route: 54.7% vs 99.7%. Given the correct source, joint complete decoding: 0.0% vs 38.0%. With only the first slot and an oracle address, paired boundary change: 0.0% vs 99.5%.
- **Around the World in Eighty Days:** B vs C correct route: 58.1% vs 99.7%. Given the correct source, joint complete decoding: 0.0% vs 38.8%. With only the first slot and an oracle address, paired boundary change: 0.0% vs 100.0%.
The exact source is not passed to the evaluated reader. Source indices, oracle decode and counterfactual relationships are used for validation only. A failed two-slot response can come from either a wrong route or imperfect reconstruction after a correct route, so route accuracy and full decoded sequence are not interchangeable.

### Audit

- Same seed, head initialization, ordered dataset, update indices and budget for each B/C pair; the backbone tensor hash was unchanged during fitting. Prompt overlap audit reproduced every fit/held hash; no exact rendered prompt overlapped. The score script independently recounts reported exact, three edits, key-flip, decoy and missing-answer metrics from the archived generated strings, plus route accuracy from the archived slot IDs.
- CPU PyTorch 2.10.0+cpu; six frozen backbones remain untouched. Neither the native generator, default writer, nor published stable weights were changed.
- Reproduce the summary from `results/bc-matched-reader/run-rows.tar.gz` through the protocol's summary entry point. All experimental reader checkpoints are under `checkpoints/bc-matched-reader/`.

| Reader checkpoint | SHA-256 |
|---|---|
| `B-8441.reader.pt` | `cbcf5a0a1de8f3360c13a0cd6ba0344b9b7412e6fc93c0fe73e5d6eb5436ac05` |
| `B-8461.reader.pt` | `99fc9ed78994529ca5f3bbad43817bf7145c9f3c7c914eee7e2a5de22ff199d8` |
| `B-8489.reader.pt` | `923c64c59f9ca0a5dba8c3aed50c977b6f842c20b089c995f60490eeca2102e6` |
| `C-8441.reader.pt` | `8dc2116118304f531f74d29d0da026e4e33058a954d35e8cfd977fabf52aa46f` |
| `C-8461.reader.pt` | `50ebc9bd0659af3319b98e355e50b2940f533a6643fba86ab420205cb85ace12` |
| `C-8489.reader.pt` | `9fcaf50a930379258373503734eaf452ca5dd3bbf293ceb1a471bbd3bb857f13` |
