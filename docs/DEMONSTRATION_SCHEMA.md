# Infer a field layout from labeled examples

In the [header-swap experiment](SLOT_SCHEMA_SWAP.md), an explicit header told a trained reader how to interpret the record fields. Here that header is not an external input. Given a physical demonstration record, its ordered query, and its answer, the resolver tests the six possible layouts and emits an internal header only when exactly one remains. The demonstration symbols exclude the evaluation query tokens and both possible evaluation answers. Alice and Oz retrieval adapters are frozen.

## Results

Both frozen readers score 100% with the gold explicit header on the fresh contexts. Each row below reports **percentage answered / percentage correct over all cases**, so abstention is not counted as accuracy. The exact system ran once per base; learned matching used three seeds per base on the same contexts. See the [protocol](DEMONSTRATION_SCHEMA_PROTOCOL.md).

| Cue | Exact: answered / correct | Learned, seen symbols | Learned, two held symbols |
|---|---:|---:|---:|
| One unambiguous example | 100.00% / 100.00% | 100.00% / 100.00% | 84.18% / 84.18% |
| One ambiguous example | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% |
| Two complementary examples | 100.00% / 100.00% | 100.00% / 100.00% | 84.77% / 84.77% |
| One misleading example | 100.00% / 0.00% | 100.00% / 0.00% | 84.18% / 0.00% |
| Two contradictory examples | 0.00% / 0.00% | 0.00% / 0.00% | 7.88% / 4.69% |
| No examples | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% |

- With exact matching, two individually ambiguous examples work because they rule out different alternatives. Each alone admits two layouts; together they admit exactly one. The learned matcher trained on all nine symbols reproduced all exact candidate sets, but it had seen every token-pair identity combination used by the equality task. This is not a generalization result for that matcher.
- With two symbol identities excluded from matcher training, unseen token-pair classification accuracy was 76.56%. The learned matcher failed to detect 242 of 3,072 contradictions (7.88%), and 98 of those yielded the opposite, wrong answer. The other 144 still violate the intended refusal rule even though the chosen answer happened to match the hidden reference. Thus the hard gate alone doesn't guarantee a sound decision when its matching signal is unreliable.
- A consistent but misleading example is not a contradiction. The exact resolver accepted it and the reader gave the opposite answer in every paired case. A unique candidate only validates consistency with the provided evidence, not the truth of that evidence.

## Implication

Keep exact identity and candidate intersection for explicit symbolic records; learning that equality check added failure modes without improving this task. The reader and its selected slot are learned, but rule search is explicitly structured, limited to six layouts and pre-parsed labeled examples. This is neither unrestricted in-context learning nor a natural-language test. The next meaningful challenge is to make the evidence semantically informative without exposing direct token equality, with exact identity preserved as a control and independent evidence checks before any hard selection.

Follow-up: [ground aliases through held-out descriptions](GROUNDED_ALIASES.md).

## Reproduce

```bash
python experiments/kv_demonstration_schema.py checkpoints/v08-B-7407.pt checkpoints/schema-swap/alice-1501.pt
python experiments/kv_demonstration_schema.py checkpoints/v08-oz-B-7407.pt checkpoints/schema-swap/oz-1501.pt
```

[Per-base and per-seed results](../results/demonstration-schema/) · [Protocol](DEMONSTRATION_SCHEMA_PROTOCOL.md)

Protocol SHA-256 before execution: `b5358677f89d519bd406759c1757a4acdb634cb76fc353078deec77e337d3bbb`. No default model or frozen checkpoint changed.
