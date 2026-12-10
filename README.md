# Open Looped-PHOTON

[English](README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md)

An independent research prototype integrating recurrent computation into PHOTON’s hierarchical language modeling, with separate state for internal loops and recursive generation.

**Current marked-retrieval baseline: C.** [Run the pinned 3,300-update reader or compare with B](docs/MARKED_RETRIEVAL_BASELINE.md). The ordinary text generator is unchanged.

## Architecture

The prototype encodes tokens bottom-up into two levels of context and decodes top-down. Reconstruction feedback refines the internal states while the observed prefix stays fixed. **RecGen commits one new top-level KV entry only after a complete meta-context has been accepted.** Speculative work during an internal loop does not modify the committed cache.

This repository is an independent implementation based on the [PHOTON paper](https://aclanthology.org/2026.acl-long.1778/). [OpenPHOTON](https://github.com/nj-1015/OpenPHOTON) is a separate project and a useful research reference; it is not this repository’s code base.

## What works today

- A 12,373-parameter character model can be trained, saved and reloaded, then run through the same streaming model used in training.
- Under a fixed input and a strictly causal feedback order, the leaky recurrent update has a unique fixed point. The proof and numerical checks apply to that internal update, not to an entire free-running trajectory.
- In the current A/B test, passing the previous observed character into the first position of each fine chunk reduced held-out cross-entropy across all three matched seeds on two public-domain books. Values below are in nats per character; lower is better.

| Corpus / コーパス / 语料 | A (v0.7) | B (v0.8) | Bigram |
| --- | ---: | ---: | ---: |
| Alice | 2.8053 | 2.5761 | 2.4276 |
| Oz | 2.6594 | 2.4547 | 2.3144 |

Both character models still trail the bigram baseline in cross-entropy, and generated text remains fragmentary. These CPU experiments establish a working, testable architecture. They do not establish natural-language competence, an advantage over OpenPHOTON, or compatibility with Qwen weights.

## Run a checkpoint

On Linux with Python 3.12 and CPU PyTorch 2.10:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.10.0+cpu'
python experiments/generate.py checkpoints/v08-oz-B-7407.pt "once more the" --characters 48
```

For B checkpoints, `--recgen-write accepted-blend` enables an experimental writer that re-encodes the whole accepted block, including its final character. The default is unchanged; the [ablation and runtime checks](docs/ACCEPT_WRITE_FACTORIZATION.md) do not establish a language-quality gain.

An opt-in B reader is available with `--recgen-write accepted-blend --recgen-reader PATH`. See [matched checkpoints and limits](docs/CERTIFIED_TOP2.md); the controlled retrieval tests are not evidence of general text gains.

Use `--greedy` for greedy decoding. The [checkpoints](checkpoints/) include the first preselected seed for both A/B arms on Alice and Oz. See [the research and reproduction notes](docs/RESEARCH.md) for the dataset hashes, experiments and limits.

## Experimental RecGen KV repair

The candidate writes the last accepted character into the current value slot and adds an opt-in reader. In the lag-32 synthetic test with independent distractors, swapping only the addressed slot gave **99.3% / 99.6%** correct donor answers (Alice / Oz); removing KV returned both to **50%**. This is fixed-address retrieval, not a natural-language result. Default v0.8-B generation is unchanged.

[Report and reproduction](docs/KV_REPAIR.md) · [Changelog](CHANGELOG.md)

[Older-task regression and paired book retraining](docs/KV_REGRESSION.md): the new reader recovered single-key retrieval, but two-key interference remained and Alice/Oz did not improve. Next: test multiple queried addresses and independent values before changing the default model.

### Multikey readout (experimental)

On structured four-key records, the tied token matcher retrieved both trained and held-out keys. It also followed target-slot swaps without changing predictions when unrelated slots were swapped. [Multikey report, controls, and runnable adapters](docs/KV_MULTIKEY.md). The default language model is unchanged.

### Composite keys with variable fields (experimental)

Two-token keys worked on unseen compositions and a held-out record rotation **with a visible delimiter**. Fixed-position and order-insensitive controls failed, and removing the marker put the candidate near chance. [Protocol, results and reproduction](docs/KV_COMPOSITE_KEYS.md).

### Context-conditioned field roles (experimental)

An unmarked synthetic record can be parsed from an observed schema header after supervised role training. Removing or swapping that header signal breaks retrieval. [Results and reproduction](docs/CONTEXT_ROLES.md). This does not establish natural-language role induction.

### Coarse read, sparse routing, and fine detail (experimental)

A dense-first, index-second comparison found weak target coverage and unreliable reading even with the correct block in unseen layouts. [Protocol, full results, and runnable controls](docs/COARSE_FINE_INDEX.md). The default character model is unchanged.

### Field rearrangement (experimental)

A matched dense probe passed record/query rearrangements with invariant pooling and supervised routing, but answer-only training still missed the target. [Results, limitations, and reproduction](docs/FIELD_REARRANGEMENT.md). No sparse index or default model change.

### Answer pairs without slot labels (experimental)

A paired objective beat answer-only CE on the same edited examples, but was not a dependable improvement over equally sized IID answer training. [All seeds and negative controls](docs/KV_ANSWER_PAIRS.md). No sparse-index or default model change.

### Decoupled slot index (experimental)

A separately trained Top-2 index reached 100% on held-out synthetic record rearrangements with or without KL on top of a supervised frozen reader. [Results, training and limitations](docs/DISTILLED_SLOT_INDEX.md). The default model is unchanged.

A matched width experiment compares 15,872- and 80,480-parameter full-alphabet Top-2 readers on the same frozen 43,001-parameter base. [Results and reproducible experimental models](docs/TOP2_WIDTH.md). The default remains unchanged.

A [tested opt-in natural-prefix predictor](docs/NATURAL_PREFIX_ADDRESS.md) uses a visible unfinished word prefix to address two historical slots. It improves the qualifying cases without changing default generation; it is not general semantic retrieval.

[v0.8-C is available as an explicit writer baseline](docs/V08_C_BASELINE.md): same weights as B, accepted-blend writes only, no extra reader or default change.

## License

The original code and from-scratch checkpoints distributed in this repository are licensed under [Apache-2.0](LICENSE). Open Looped-PHOTON is an independent research project, not a Qwen release, and these checkpoints contain no Qwen weights. Third-party dependencies, referenced papers, and training texts are not licensed by this repository; their own terms apply.

## Support this project

[GitHub Sponsors](https://github.com/sponsors/Tests4gptplay) · [Ko-fi](https://ko-fi.com/kou392350) · [Alipay](SPONSOR.md)
