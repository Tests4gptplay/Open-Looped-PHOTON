# Preregistered C retrieval transfer to short narrative questions

**Scope:** English, character-level, four-letter names, controlled synthetic statements inserted in held public-domain book excerpts. Statements and questions use ordinary words, not digits, codes or fixed key markers. This is a first transfer test, not QA on naturally annotated books, unprompted memory use, or a general language-model benchmark.

**Architecture and comparison:** freeze the current retrieval baseline's C-8441 accepted-blend writer (two Loop passes, identical published tensors). Train a new readout, rather than applying the existing marked-code readout to English unchanged. Training signals are KV character reconstruction, answer-start location, and full-value decoding. The question is observed separately and embedded as a complete string; the readout searches every cached character position plus null. The generator uses only the selected KV features and its own previous outputs. No raw history, raw text parse, name dictionary, teacher labels, or slot ID is passed to the scored readout. Reader-off instead gives the same history and visible question to the unchanged native generator. A correct-address diagnostic is labelled oracle, not counted as a live result.

**Data and holdouts:** 1,536 96-character passages built on Alice and Dorian Gray train carriers with two competing stated facts. Three reader seeds (9621, 9643, 9677), 1,350 AdamW updates at batch size 32, with identical frozen writer and fit data. Hold out the names (disjoint from all readout training names) and carrier books *A Tale of Two Cities* and *The Adventures of Tom Sawyer*. Use *The War of the Worlds* for descriptive development checks. Use 128 counterfactual families per book/template stratum, split exactly evenly between near and far source locations; test both known sentence/question patterns and a held paraphrase pattern. Roles remain a small shared vocabulary; the native writer's earlier use of any name is not excluded.

**Scoring and gate:** a joint success means the entire name and end period are generated correctly on the original, on a same-length target-name replacement with the same question, and after switching the question to the other role in the same history. Keep the wrong-name edit, missing-role question and same-length deletion of the answer statement separate. Record exact location, oracle full-name generation, and whether absence emits a period first. At the familiar-template primary endpoint on *both* held books, in at least two common seeds, require joint exact ≥30%, ≥15 percentage points gain over reader-off, initial exact location ≥80%, ≥90% decoy preservation conditional on an initially correct answer, and ≥85% correct stop for each absence control. Paraphrase is separately measured, not a condition for the familiar-template verdict. Do not change these rules after scoring.

**Plain prose:** the experimental reader is invoked only with an explicit question argument. Ordinary prose with no question follows the original C code path; check identical logits and generated tokens with and without the reader installed. This does not demonstrate safe automatic question detection.

From the repo, Python 3.12 / CPU PyTorch 2.10, with Gutenberg files as DATA/ID.txt (checksums in code):

```sh
python experiments/kv_c_narrative_retrieval.py DATA --cache fit.pt --prepare
python experiments/kv_c_narrative_retrieval.py DATA --cache fit.pt --seed 9621 --save c-narrative-9621.pt > 9621.json
# Repeat with seeds 9643 and 9677; report each seed and all controls.
```
