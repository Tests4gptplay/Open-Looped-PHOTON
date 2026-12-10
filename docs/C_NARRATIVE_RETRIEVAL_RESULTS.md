# Frozen C on natural questions over controlled narrative facts

[Frozen protocol](C_NARRATIVE_RETRIEVAL_PROTOCOL.md), commit `d37b7fd29e68c5f1b7c0b0f4c925b57e7a5a44d7`. Names and book carriers are held out for the readout. The C writer is identical to the marked-retrieval baseline writer; this experiment trains a different, character-addressed readout and does not change the marked baseline.

**The prescribed transfer gate did not pass.** Common passing seeds on both books: none. No model/default promotion.

### Paired generation and addressing

Each panel contains 128 families, evenly split near/far. Cells average the same three seeds. “Joint” requires the original, the changed target name and the changed query, all with the exact four-letter name and generated end period. The stop metrics below require the first generated character to be a period; routing-to-null rates are separately retained in the summary.

| Book | Pattern | Native joint | With reader exact / joint | Correct location | Right-address diagnostic joint | Keep answer after irrelevant edit | Stop for absent role / deleted fact |
|---|---|---:|---:|---:|---:|---:|---:|
| The War of the Worlds (development) | familiar | 0.0% | 2.1% / 0.0% | 78.6% | 0.0% | 100.0% | 77.3% / 89.6% |
| The War of the Worlds (development) | paraphrase | 0.0% | 0.0% / 0.0% | 2.6% | 0.0% | n/a | 92.7% / 95.8% |
| A Tale of Two Cities | familiar | 0.0% | 1.6% / 0.0% | 81.5% | 0.0% | 100.0% | 77.1% / 87.2% |
| A Tale of Two Cities | paraphrase | 0.0% | 0.0% / 0.0% | 0.3% | 0.0% | n/a | 92.2% / 96.4% |
| The Adventures of Tom Sawyer | familiar | 0.0% | 2.3% / 0.0% | 75.0% | 0.0% | 100.0% | 71.1% / 84.4% |
| The Adventures of Tom Sawyer | paraphrase | 0.0% | 0.0% / 0.0% | 1.6% | 0.0% | n/a | 95.3% / 96.4% |

A decoy preservation rate is conditional on a correct original; it does not reward a wrong but constant answer. The right-address diagnostic supplies the true position only to isolate decoding. It is never present in the scored on path.

### Where errors concentrate

- **A Tale of Two Cities / familiar:** far: 0.0% joint, 78.6% correct location; near: 0.0% joint, 84.4% correct location. Among emitted original strings ending in a period, 48.7% reproduced a training-list name.
- **A Tale of Two Cities / paraphrase:** far: 0.0% joint, 0.0% correct location; near: 0.0% joint, 0.5% correct location. Among emitted original strings ending in a period, 10.4% reproduced a training-list name.
- **The Adventures of Tom Sawyer / familiar:** far: 0.0% joint, 71.9% correct location; near: 0.0% joint, 78.1% correct location. Among emitted original strings ending in a period, 43.0% reproduced a training-list name.
- **The Adventures of Tom Sawyer / paraphrase:** far: 0.0% joint, 1.0% correct location; near: 0.0% joint, 2.1% correct location. Among emitted original strings ending in a period, 12.5% reproduced a training-list name.

**Exploratory, seed 9621 only:** decoding all four characters independently from the reconstruction head at the true position (no AR name decoder or delimiter scoring) gave original exact names of 6.2%, 6.2% on the two held books, and 0% exact on both the original and switched target. The wrong address recovered no exact original names. Some character information is present, but explicitly isolating reconstruction did not recover complete counterfactual pairs. This is not a gate or proof that the cache fundamentally cannot store names.

The readout has 125,167 trainable parameters, with 89 allowed training names and 51 nonoverlapping held names. Every raw joint/decoy/absence boolean and the location match is independently recounted from archived strings and positions. The off arm uses the same observations and no task head. All familiar/paraphrase positions, both absence labels, pre- and post-readout outputs, and per-seed learning traces are retained.

**Ordinary prose:** all 384 no-question continuations (128 per book, shared across seeds) produced identical logits and greedy sequences with and without the reader. This is dispatch isolation by design: the new mode explicitly takes a question and is not automatically enabled on ordinary text. It is not a claim that an automatic gate would avoid regressions.

**Scope:** English name retrieval using controlled statements in book excerpts. Roles are known, names are four letters and unseen by the readout, and an explicit natural question is supplied. Even the new question template repeats the exact role word from the matching fact; it does not test aliases or binding the same role to two different people. This does not establish spontaneous use in ordinary generation, language reasoning, arbitrary paraphrase understanding, or benefits from changing Loop depth.

### Artifacts

Extract `results/c-narrative-retrieval/run-rows.tar.gz` and run `python experiments/kv_c_narrative_summary.py OUT` against the extracted directory. The heads are experiments only and do not change the default marked retrieval entry point. Their archived SHA-256 values:
- `9621.pt`: `0cf91cbcd57856c93afd73b3d7932adbb9b65700d7ab070dfe960effca227549`
- `9643.pt`: `33d2f01978f738f5f3b1204f6b54b69dbe9170cedff2a7407e284a114a5f7a93`
- `9677.pt`: `d52fe2af596bca4403472ec4dc6fcbbe11f2d212224131184dad42059edbe8d7`

### Next discriminating experiment

Keep C and the explicit-key baseline fixed. First test a literal decoder under a known correct address, with broadly recombined character strings reserved by whole name and with matched one-character counterfactuals. A passed oracle value test is not a live result, but it would show that solving the router could help. Until then, end-to-end failure cannot be blamed on routing alone. Treat unseen wording as a separate routing test rather than compensating by increasing Loop depth.
