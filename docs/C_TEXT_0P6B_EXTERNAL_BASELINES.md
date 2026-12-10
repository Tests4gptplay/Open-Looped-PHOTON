# External references for the no-Loop 0.6B baseline

The current training run stays on Text C with no decoder feedback loop.
Do not initialize it from another model or alter the active run to match a benchmark.

| Role | Reference | What it answers |
|---|---|---|
| Primary, available | [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/main) | Approximately the same parameter count; pretrained dense text completion, without the chat model's post-training. Verify vocab/IDs before using shared token windows. |
| Teacher reference, available | [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | The released Qwen family checkpoint named by OpenPHOTON; a teacher target, **not** the student. |
| Early-learning sanity check, available | [Pythia-410M](https://huggingface.co/EleutherAI/pythia-410m) | Published early pretraining snapshots can bracket training maturity. Different size, corpus and tokenizer; an early-curve control, not a parameter-matched ranking. |
| Hybrid efficiency reference, available | [LFM2-700M](https://huggingface.co/LiquidAI/LFM2-700M) | Compare practical decode memory and throughput at a nearby scale; different tokenizer, training and architecture, not a substitute for the same-token quality comparison. |
| Direct distillation reference, weights not verified public | [nj-1015/OpenPHOTON](https://github.com/nj-1015/OpenPHOTON#quickstart) | Converted a pretrained Qwen3-0.6B with staged distillation. The repository describes its S3 trial (0.5B tokens) and a teacher perplexity gap of about 7x on its own held-out probe. The linked checkpoint is marked pending and GitHub Releases has no artifacts; no absolute quality parity can be inferred. |

## Measurements and controls

1. **Prediction quality.** Evaluate the same 64 frozen 128-token windows
   (8,128 scored next-token predictions), same token IDs and boundaries,
   no chat template, same scored positions. Text C logits at positions
   1..127 predict tokens 1..127; Qwen causal logits at 0..126 predict those
   same tokens. Verify tokenizer compatibility on all held-out texts rather
   than assuming it. Report natural-log loss by book, mean loss, perplexity
   and the perplexity ratio to Qwen, with the exact model revision and
   checkpoint step. Published PPLs from other datasets are not comparable.
   For any model with a different tokenizer, score the same held-out raw
   text in aligned document slices and use bits per UTF-8 byte with
   documented token-boundary and coverage handling, not token perplexity.
2. **Free generation.** Use fixed raw text prompts, greedy decode with no
   model-specific chat cues, equal output budgets for compatible tokenizers,
   and record repetition, prompt consistency and coherence. Disclose that
   this suite does not quantify instruction following or all languages.
3. **Inference systems.** Same host, dtype, CPU threads and context length,
   batch 1, warmup fixed; measure prefill, per-token decode time and peak RSS
   separately. Report persistent context state in actual bytes, separating
   KV from other retained state and temporary workspace. As a geometry
   check, Text C's coarse stack caches 7 layers by 512 sites after 2,048
   tokens (3,584 layer-sites), versus 28 by 2,048 (57,344) for flat Qwen,
   matching the published growing-cache entry ratio, not proving equal
   memory, speed or language quality.

At this point the policy is fixed, not yet a measured cross-model result.
The running scratch-trained Text C arm targets 130,048 new scored tokens.
Matching parameter count does not match training maturity. Use the same
harness for an actual OpenPHOTON checkpoint if the authors release one;
keep Qwen results named as Qwen, never as an OpenPHOTON stand-in result.

## Stage gate before a hierarchical Loop experiment

1. Train **no Loop** first. The primary checkpoint is the official
   [Qwen3-0.6B-Base revision](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd).
   Its tokenizer file and the pinned Text C file have different byte hashes,
   but their encoded IDs were verified identical on all four original held-out
   books (637,757 tokens total, no special tokens). Scoring position alignment
   was unit-checked with a known-answer sequence. An engineering readiness
   threshold, not an equivalence claim: on the fixed four-book probe, pooled
   perplexity ratio (Text C / Base) at most 1.10, and at most 1.15 on at least
   three books. A pass still needs confirmation on a separate untouched
   holdout and a fixed free-generation probe. Report resource performance
   separately. Do not define a win by adjusting the threshold after seeing
   results.
2. Only after that gate, lock the Loop design and evaluation: compare local,
   chain, and nested feedback, varying placement, rounds, and feedback
   strengths one at a time. Preserve causal scoring and do not let an
   internal refinement append history. Keep a no-Loop control and compare
   under both fixed token exposure and fixed measured compute.
3. Train the selected Looped variant, using matched initialization and data
   so training effects can be separated from extra inference passes.
   Report actual updates, held metrics, and CPU/memory; a smoke pass is not
   a quality gain.

The upcoming exposure tier increases to 6,144 unique windows (780,288 scored
tokens cumulative), preserving the first 1,024 windows and holdout exactly.
This is a staged budget, not a promise of reaching the pretrained reference.
