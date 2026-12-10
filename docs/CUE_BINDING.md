# Bind polarity cues, then intersect evidence

The [previous round](ORDERED_NEGATION.md) separated polarity from shape identity, but its parser still rejected every complementary example. This round replaces global selection with a cue-to-mention relation, followed by explicit constraints. “Reject ring” excludes ring; it does not assert one of the two remaining shapes. Each demonstration emits a set of possible layouts. We answer only if the intersection of all sets is a singleton.

## Results on the controlled benchmark

The train and test use different templates. Known cue polarity, known typed vocabulary, and explicit clause boundaries are provided. We compared a closest-mention heuristic, a simple within-clause control, a trained edge scorer, and an oracle. No main-task answers or schemas were used for attachment training. The frozen Alice/Oz readers evaluate the same cases.

| Case | Closest mention | Clause control | Learned relation |
|---|---:|---:|---:|
| Clean single example, correct | 0% | 100% | 100% |
| Two complementary examples, correct | 0% | 100% | 100% |
| Force one layout per example before combining, correct | 0% | 50% | 50% |
| Contradictions accepted | 0% | 0% | 0% |
| Underdetermined negative-only examples accepted | 0% | 0% | 0% |
| Assertions swapped with the same words, opposite answer | 0% | 100% | 100% |

The closest heuristic also answered no clean questions: its zero conflict acceptance is not evidence of successful disambiguation. The learned relation classifier recovered the exact candidate set in all held cases at all three seeds on both bases. In the complementary condition, each example leaves two layouts; only the intersection determines the correct one. The forced-single control breaks ties in a fixed order and discards half the queries before the reader can answer.

The clause control matches the learned scorer on this synthetic grammar. Prefer the simpler clause rule for this interface, not the trained scorer by default. The rule assumes known clause delimiters and supplied cue signs, and has not been shown to handle unrestricted syntax. A consistent but wrong premise can still yield a wrong final answer; candidate-set consistency is not fact checking.

## Exit criteria and remaining gate

The controlled-sidecar gate specified at least 95% correct on clean single and complementary cases, at most 1% wrong on clean cases, and no accepted conflicts in this stress set. Both clause and learned arms passed. This closes the structured benchmark; more toy paraphrase rounds are not a substitute for a test on the main model.

The remaining prototype gate is an opt-in native streaming integration followed by a matched natural-text A/B. Keep v0.8-B as baseline, audit commit-only writes and prefix/step parity, and compare equal-budget runs on held-out Alice and Oz. Keep the same causal inputs across arms; label any structured side information. Report per-seed character cross-entropy and cache/compute overhead. Include a null or shuffled retrieval control and inspect causal slot swaps. If the adapter cannot help under a fair test, record the negative result and keep it optional. This is a decision gate, not a promised quality gain or a claim about a general LLM.

Follow-up: [native streaming integration and matched natural-text results](NATIVE_STREAM_READOUT.md).

## Reproduce

```bash
python experiments/kv_cue_binding.py checkpoints/v08-B-7407.pt checkpoints/schema-swap/alice-1501.pt
python experiments/kv_cue_binding.py checkpoints/v08-oz-B-7407.pt checkpoints/schema-swap/oz-1501.pt
```

[Protocol](CUE_BINDING_PROTOCOL.md) · [Results by seed and base](../results/cue-binding/)

Pre-execution protocol SHA-256: `c7d506aa7ab54c860ef70df7063e11502fe1371902291b4963c9e2038dc1a389`. Defaults and public weights are unchanged.
