# Changelog

## 2026-12-10 — Controlled narrative transfer does not clear the gate

- Frozen C locates many facts under familiar wording, but unseen full-name recall remains at zero in paired counterfactuals even at the correct location. [Protocol, diagnostics and raw outputs](docs/C_NARRATIVE_RETRIEVAL_RESULTS.md). Marked retrieval and ordinary-generation defaults are unchanged.

## 2026-12-10 — C is the marked-key retrieval research baseline

- Added a [hash-pinned C retrieval entry point](docs/MARKED_RETRIEVAL_BASELINE.md) using the validated 3,300-update reader. B remains an explicit matched control. No changes to the ordinary generator or existing weights.

## 2026-12-10 — B versus C with two Loop passes fixed

- Compare matched 43K B/C continuation on unseen natural prose and fully autonomous counterfactuals without the extra reader. Neither clears the natural superiority criterion; the prior C writer result is not an end-to-end win. [Reports, reloaded weights and timing](docs/BC_FIXED_LOOP.md).

## 2026-12-10 — Continued C literal-reader training

- Fixed C writer, inverse architecture and parameters. Same-data continuation and expanded training reach the explicit-task paired gate; expansion does not uniformly beat more optimization on the same data. Added a separate [experimental C reader checkpoint and validation](docs/ANCHOR_SUFFIX_SLOTS_EXPAND.md), not a default change.

## 2026-12-10 — Named v0.8-C accepted-blend writer baseline

- Added explicit C and matched B entry points over the unchanged large backbone. C is the existing accepted-blend writer only; readers remain separate, and normal generation still uses the existing default. [Baseline and acceptance checks](docs/V08_C_BASELINE.md).

## 2026-12-10 — Blind prefix transfer and explicit cue-switch audit

- Two unseen books retain next-character gains but miss the full-suffix transfer criterion. Explicit anchor switches locate both competing slots, but the unchanged readout does not pass paired whole-suffix accuracy. [Protocol, raw panels and no-promotion decision](docs/PREFIX_ANCHOR_RESULTS.md).

## 2026-12-10 — Opt-in visible-prefix natural continuation

- A naturally observed word prefix addresses two latent slots. A conservative probability mix clears the held correct/wrong/survey gate; the more aggressive mode does not. [Tested checkpoint, opt-in command and limitations](docs/NATURAL_PREFIX_ADDRESS.md). No default change.

## 2026-12-10 — Natural write held fixed: routing and utility gate

- Replayed and froze the previous readouts. Recalibrating the old gate turns off all contributions; utility gating is rarely useful and the reranker fails to improve held source selection. [Analysis, calibration and raw controls](docs/NATURAL_ROUTING_GUARD.md). Default unchanged.

## 2026-12-10 — Accepted-blend natural KV transfer

- In unchanged natural prose, swapping only the true historical pair from the accepted-blend writer improves exact-source readout; learned selection and abstention remain insufficient on held controls. [Analysis, protocol and raw results](docs/NATURAL_BLEND_TRANSFER.md). Default unchanged.

## 2026-12-10 — Isolate whole-value Top-2 write loss

- With an explicit visible query, native write loses a boundary field in the exact two-slot record. Accepted-blend removes those collisions and yields 99.6% controlled full-value accuracy; no default or natural-language claim. [Protocol, counterfactual controls and raw runs](docs/FULL_VALUE_LOCALIZE.md).

## 2026-12-10 — Wider full-alphabet Top-2 experiment

- Trained 15,872- and 80,480-parameter readers on identical natural examples using one frozen 43,001-parameter base. Wider fits training better but misses held width-advancement gates. [Analysis, three seeds and two experimental checkpoints](docs/TOP2_WIDTH.md). No default change.

## 2026-12-10 — Natural readout vs width controls

- Forced exact and foil slots on a natural lexical panel, then compared two v0.8-B widths under matched training data. Wider improves held character prediction, but neither study establishes useful distant-memory readout. [Protocol, interpretation, and raw runs](docs/NATURAL_SLOT_CAPACITY.md). Default unchanged.

## 2026-12-10 — Top-2 paraphrase adaptation

- Isolated query recognition from value readout. Training the readout restores exact-source pairs on held English requests, but early-key wording is still unreliable and the candidate misses the preset gate. [Protocol, analysis, and raw runs](docs/TOP2_PARAPHRASE.md). No default or checkpoint change.

## 2026-12-10 — Zero-shot Top-2 transfer test

- The published reader re-passed the exact format but stayed inactive on two English paraphrases and a pinned LAMBADA subset. Forced-key and forced-slot diagnostics isolated both query recognition and format-shift readout failure. [Protocol and results](docs/TOP2_TRANSFER.md).

## 2026-12-10 — Top-2 with learned key agreement

- Gate the extra value read on matching decoded keys. The controlled and replay tests pass; the failed first gate remains documented. Added a base-matched opt-in reader without changing defaults. [Results, remaining misses and scope](docs/CERTIFIED_TOP2.md).

## 2026-12-10 — Targeted Top-2 failure record

- Targeted ranking and counterfactual readouts worked in the controlled task, but a soft retrieval gate often fired when the query key was absent. Preserved [all seeds, failure cases and diagnostics](docs/TARGETED_TOP2.md); no CLI promotion.

## 2026-12-10 — Accepted-blend natural-text promotion test

- Matched the native and repaired writer fine-tunes on Alice/Oz; the candidate does not clear the default-promotion gate. [Preregistered decision, measurements and raw runs](docs/ACCEPT_BLEND_PROMOTION.md).

## 2026-12-10 — Opt-in accepted-block writer

- Factored accepted-block re-encoding from the direct-tail V residual. Only the re-encoding is needed to clear the controlled gates. Added the B-checkpoint-only `--recgen-write accepted-blend` switch, with the default path unchanged. [Ablation and runtime checks](docs/ACCEPT_WRITE_FACTORIZATION.md).

## 2026-12-10 — Oracle-slot attribution

- Separated routing from exact-source write loss on prose-carried causal pairs. Final-token edits do not change the native source slot; the accept-time writer restores readout in this controlled task. Forcing the previous prose reader onto the source groups did not establish a natural-language benefit. [Protocol and results](docs/ORACLE_SLOT.md).

## 2026-12-10 — Natural remote-mention counterfactual

- Preregistered two lexical diagnostics and held the last 40 characters fixed. The samples fell below the minimum and did not establish an incremental Top-2 advantage. [Results and exploratory slot check](docs/REMOTE_MENTION.md). Default model unchanged.

## 2026-12-10 — Native-stream candidate readout

- Added an opt-in read over committed RecGen KV with live-output, causal-cache and replay contracts. In a matched Alice/Oz book test the Top-2 adapter did not beat local readout consistently. [Results and promotion decision](docs/NATIVE_STREAM_READOUT.md). Default v0.8-B stays unchanged.

## 2026-12-10 — Cue binding and complementary evidence

- Attached polarity cues to shape mentions and intersected candidate layout sets. The controlled sidecar passes the clean and conflict gates. A simple clause rule matched the trained relation scorer. [Results and remaining integration gate](docs/CUE_BINDING.md). No default-model changes.

## 2026-12-10 — Ordered negation and factorized polarity

- Measured a weak direct sequence baseline, then factored affirmation scope from lexical identity. Held-combination accuracy improved, but template transfer and complementary-cue retrieval did not pass. [Both protocols and results](docs/ORDERED_NEGATION.md). No default-model changes.

## 2026-12-10 — Grounded aliases and paraphrases

- A trained two-attribute decoder recovered all candidate layouts across held-out description templates and attribute combinations. Single-attribute controls confused contradictions; a matched negation probe exposed the bag-of-words limit. [Protocol and results](docs/GROUNDED_ALIASES.md). No default-model changes.

## 2026-12-10 — Inferring record schema from labeled examples

- Removed the external schema header. Single unambiguous or two complementary cues recovered the layout; exact matching abstained under ambiguity or contradiction. The learned matcher with two held-out symbols falsely accepted some contradictions. [Results and limits](docs/DEMONSTRATION_SCHEMA.md). No change to the default model.

## 2026-12-10 — Slot lookup under a changing schema

- Tested identical record/query pairs with different valid headers and contrasting answers. Published [held-out schema results, controls and weights](docs/SLOT_SCHEMA_SWAP.md). The default model is unchanged.

## 2026-12-10 — Slot-index hard-negative evaluation

- Stress-tested unchanged answer-only and distilled Top-2 indexers on fresh contexts with up to 24 controlled decoy slots. Under the primary mixed condition, Top-1 was 100.00% without and 100.00% with distillation. [Protocol, per-seed results and paired counts](docs/SLOT_INDEX_HARD_NEGATIVES.md). No default-model change.

## 2026-12-10 — Decoupled dense-to-sparse slot training

- Trained an independent coarse slot index with a quality-gated dense reader, matched answer-only and KL-distilled controls, and Top-2 adaptation. All six runs per arm passed the synthetic shuffle test; distillation sharpened scores without improving measured accuracy.
- Published the [protocol, results and limits](docs/DISTILLED_SLOT_INDEX.md), traces, split audit and fixed-seed checkpoints. Default generation and native RecGen are unchanged.

## 2026-12-10 — Answer pairs without slot labels

- Ran the [locked protocol](docs/ANSWER_PAIRS_PROTOCOL.md): IID answer control, matched triplet CE, and an output-pair objective, without slot labels in training.
- Published [mixed results and all seeds](docs/KV_ANSWER_PAIRS.md), a split audit and two preselected adapters including a failed run. No Top-K or default model change.

## 2026-12-10 — Dense field-rearrangement test

- Ran the [locked paired layout protocol](docs/FIELD_REARRANGEMENT_PROTOCOL.md) with equal-size flat and invariant coarse probes, a fine-token reader, and target/irrelevant slot changes.
- Published [the pass under explicit training supervision and the answer-only negative control](docs/FIELD_REARRANGEMENT.md), raw runs, and two reproducible adapters. No Top-K or default-model change.

## 2026-12-10 — Dense coarse read, sparse index, and fine reread

- Separated fixed and learned coarse writes, dense and Top-K reads, and both oracle-block fine and coarse reads in a [locked diagnostic](docs/COARSE_FINE_INDEX_PROTOCOL.md).
- Recorded weak dense retrieval, low target-block coverage, and layout failures in the [report](docs/COARSE_FINE_INDEX.md). Included target/irrelevant swaps, matched layouts, a held-out split audit, raw results, and two preselected experimental checkpoint sets. No default model change.

## 2026-12-10 — Context-conditioned role parsing (experimental)

- Tested delimiter-free records on unseen role assignments and field permutations using an observed schema header and supervised field labels.
- Added fixed-reader controls: hand-coded oracle, embedding similarities without exact equality, no parser context, wrong schema, and no KV. [Results and limits](docs/CONTEXT_ROLES.md), protocol, raw metrics and two reproducible adapters are available. No change to default generation.

## 2026-12-10 — Composite keys and variable fields (experimental)

- Locked the [feasibility protocol](docs/COMPOSITE_KEY_PROTOCOL.md) before scoring; added unseen ordered key pairs, held-out field rotation, reversal collisions, and a marker-removal test.
- Published [the measured results](docs/KV_COMPOSITE_KEYS.md), including failed fixed-position and unordered comparators, a split audit, and two preselected adapters. Marked records pass; removing the marker does not. Default v0.8-B generation is unchanged.

## 2026-12-10 — Multikey RecGen retrieval (experimental)

- Added a completed-group key residual and a query-conditioned reader, with the original value-only writer as a matched control.
- Added randomized four-key tests, fixed-cache query changes, target-only and irrelevant-slot replacements, no-KV controls, and an unseen-key split. Kept the learned-attention transfer failure and the tied-embedding result side by side.
- Published [the multikey report](docs/KV_MULTIKEY.md), raw runs, reproducible checks, and four seed-1501 adapters. No changes to default generation, cache width, or licensing.

## 2026-12-10 — RecGen KV regression across tasks

- Reproduced legacy bulk-prefill binding results and all six native Alice/Oz runs; added matched streaming interventions so both records actually exercise the changed writer.
- Published [the regression report](docs/KV_REGRESSION.md), five reproduction scripts, and raw results. Single-key retrieval reached 89/89 with a task reader; two-key non-target swaps still changed 33/94 answers. Matched book retraining did not improve mean held-out cross-entropy.
- Kept default v0.8-B, existing checkpoints, and licensing unchanged.

## 2026-12-10 — RecGen KV repair (experimental)

- Published the controlled RecGen write/read diagnosis, including the FP32/FP64 check and staged decoder measurements.
- Added an opt-in completed-group writer and direct value residual without adding cache slots, plus a trained KV reader and two seed-9011 adapter checkpoints.
- Added the independent-distractor benchmark, target-slot swap and no-KV controls, real greedy checks, and a writer-only natural-text regression check. Kept the failed opposite-value distractor control so the shortcut is visible.
- Added [the research report and reproduction commands](docs/KV_REPAIR.md), checkpoint checksums, and links in all three READMEs. Default v0.8-B generation, original checkpoints, and Apache-2.0 licensing are unchanged.

## 2026-12-10 — Initial public research snapshot

- Published the runnable v0.4–v0.8 prototypes, four Alice/Oz base checkpoints, and held-out results.
- Added English, Japanese, and Simplified Chinese READMEs, project sponsorship links, and Apache-2.0 licensing for original code and project-trained checkpoints.
