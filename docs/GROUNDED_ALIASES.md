# Grounded aliases and held-out descriptions

The [labeled-demonstration experiment](DEMONSTRATION_SCHEMA.md) relied on equal token strings. Here a record gives opaque symbols, the example query and answer give descriptions, and a fresh episode-local glossary grounds the symbols in typed attributes. For example, two separate descriptions can both designate a copper disc, but a copper ring must remain a different referent. Both schema readers remain frozen.

The model trained only a two-head bag-of-words decoder for material and shape. The test uses familiar vocabulary but four held-out templates and three held-out attribute combinations. The glossary and the demonstration use different known synonym variants. In each paired episode, codes are independently permuted and the first two example referents deliberately share a material while differing in shape. Neither schema labels nor target answers train the new decoder.

## Results

Each cell is **coverage / accuracy over all queries**. A correct answer to a contradictory case still violates the intended abstention rule.

| Evidence | Exact string | Word overlap | Material only | Shape only | Learned two attributes | Oracle two attributes |
|---|---:|---:|---:|---:|---:|---:|
| Single | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 100.00% / 100.00% | 100.00% / 100.00% |
| Two complementary | 0.00% / 0.00% | 0.00% / 0.00% | 71.88% / 71.88% | 0.00% / 0.00% | 100.00% / 100.00% | 100.00% / 100.00% |
| Ambiguous | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% |
| Contradictory | 0.00% / 0.00% | 0.00% / 0.00% | 71.88% / 0.00% | 23.44% / 23.44% | 0.00% / 0.00% | 0.00% / 0.00% |
| Missing glossary | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% |
| Misleading | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 100.00% / 0.00% | 100.00% / 0.00% |
| Corrupted glossary | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 100.00% / 0.00% | 100.00% / 0.00% |
| No examples | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% |

- All six learned-arm runs recovered every oracle candidate set in all eight cases. They selected the right slot and answer on all 3,072 query-run predictions for each clean setup. Both lexical controls always abstained on the clean paraphrased examples; this set deliberately varies the attribute words, so it is not a ranking of general lexical methods.
- Requiring both attributes matters. The material-only control incorrectly answered 736 of 1,024 contradictions (71.88%), always with the opposite answer. The shape-only control answered 240 of 1,024 contradictions (23.44%); those answers happen to agree with the hidden reference but still fail the contradiction check.
- The attribute decoder scored 100% on 144 templated descriptions, including all 48 with held-out combinations, at every seed. On the 18 matched negation descriptions, all three seeds achieved 50%. These two tests distinguish compositional attribute recognition from following what is asserted or denied.


Uniqueness is about evidence consistency, not evidence truth. The corrupted glossary is a controlled counterfactual that swaps two referents while leaving the query, target records, and descriptions supplied by the demonstration untouched. For this intervention, an internally consistent alternative may be wrong relative to the hidden reference. With no glossary, the opaque codes are not grounded; the gate abstains rather than inventing a correspondence.

## Limits and next experiment

This is compositional grounding in a predefined two-attribute ontology, not language-model comprehension, unfamiliar-vocabulary induction, or open-ended paraphrase matching. The symbolic intersection search still supplies the known six-layout hypothesis space. A separate parser-only control swaps “not a ring; it is a disc” and “not a disc; it is a ring.” Their bag-of-words vectors are identical; each pair therefore puts an upper limit of 50% on that architecture. Use a small order-aware encoder next, then check whether it respects negation and correction without merging near matches.

Follow-up: [test an order-aware and a factorized polarity parser](ORDERED_NEGATION.md).

## Reproduce

```bash
python experiments/kv_grounded_aliases.py checkpoints/v08-B-7407.pt checkpoints/schema-swap/alice-1501.pt
python experiments/kv_grounded_aliases.py checkpoints/v08-oz-B-7407.pt checkpoints/schema-swap/oz-1501.pt
```

[Protocol](GROUNDED_ALIASES_PROTOCOL.md) · [Raw outputs and summary](../results/grounded-aliases/)

No default or public checkpoint changed. Protocol SHA-256 before execution: `28a4500cd4ac0b56424afd3e1613d9f3cae1aa26ecd009e8c7a8f9bbc0cacdf6`.
