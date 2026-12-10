# Ordered descriptions: what is affirmed, and what is denied?

The [grounded-alias experiment](GROUNDED_ALIASES.md) worked for paraphrases, but its word-bag parser could not distinguish two descriptions with identical words and opposite assertions. This round first tests a learned sequence encoder, then asks whether it helps to separate the scope of the assertion from the identity of the mentioned item.

## Two experiments, same readers

- **Locked first attempt:** a small bidirectional GRU predicts material and shape jointly from ordered words. It is compared with a matched word bag and first/last shape heuristics. The train split has 288 rows, and no labeled examples of three material/affirmed-shape combinations.
- **Diagnostic follow-up:** a different GRU sees generic placeholders at positions occupied by known material and shape terms. It selects the *affirmed mention*, and a fixed lexicon reads the original token at that position. This changes the inductive bias and output supervision structure, not the train rows. New templates are added only to evaluation.
- **End to end:** the frozen Alice/Oz adapters receive only an inferred schema. Swapping the affirmed and denied shapes leaves the same tokens in each description, the same glossary, the same demonstration record, and the same target query. For the two key fields, the intervention implies the opposite layout and answer. Contradictory evidence should cause abstention.

## Parser results

| Parser | Joint attribute accuracy | Both readings correct | Held combinations | Postposed negation | Fresh core | Fresh postposed |
|---|---:|---:|---:|---:|---:|---:|
| first | 50.00% | 50.00% | 50.00% | 50.00% | not run | not run |
| last | 50.00% | 50.00% | 50.00% | 50.00% | not run | not run |
| bow | 43.29% | 0.00% | 0.00% | 49.54% | not run | not run |
| gru | 52.31% | 19.44% | 0.00% | 29.17% | not run | not run |
| factorized | 75.00% | 75.00% | 75.00% | 50.00% | 66.67% | 100.00% |

## Retrieval results

Entries are coverage / correct answer rate over all queries, except the last column, which gives the opposite-answer rate. A contradiction should never be answered.

| Front end | Single cue | Complementary cues | Contradiction coverage | Assertion swap, opposite answer |
|---|---:|---:|---:|---:|
| oracle | 100.00% / 100.00% | 100.00% / 100.00% | 0.00% | 100.00% |
| first | 25.00% / 0.00% | 0.00% / 0.00% | 0.00% | 0.00% |
| last | 25.00% / 0.00% | 0.00% / 0.00% | 0.00% | 0.00% |
| bow | 10.87% / 6.02% | 3.97% / 3.84% | 2.15% | 4.65% |
| gru | 11.13% / 9.31% | 11.00% / 10.87% | 3.84% | 11.85% |
| factorized | 25.00% / 25.00% | 0.00% / 0.00% | 0.00% | 25.00% |

- Word bags cannot differentiate the paired meaning; none got both members right. The joint GRU got both members right on 19.44% of core pairs but failed all held material/shape combinations. Postposed-negation transfer dropped to 29.17%. Providing the correct attributes to the identical frozen slot reader gave full retrieval accuracy, localizing the remaining failure to the description parser or its resulting candidate set.
- Factoring polarity from identity rescued the held attribute combinations (0% to 75%) and made the core paired score 75%. However, the two fresh template sets gave 66.67% and 100%, while the original postposed set was only 50%. This is construction-specific generalization, not a robust scope parser.
- The factorized parser answered 768 of 3,072 single-cue predictions, all correctly, and gave the opposite answer on 768 assertion-swap queries. But it abstained on every complementary-cue prediction, so it is not a full replacement for the prior resolver. Zero answers under contradiction do not by themselves demonstrate reliable conflict handling when clean coverage is also low.
- Do not integrate this encoder into the default. Next isolate positive/negative cue attachment using paired edits that preserve identities, vary clause order and place cues on both sides of a mention; hold out constructions as well as vocabulary combinations. Require recovery on the complementary-cue path before testing natural-language impact.


No new default or native RecGen path. These adapters operate on a controlled material/shape ontology and an explicit episode-local glossary. The results do not establish natural-language modeling improvements. Because the same parser training and contexts are reused across the frozen Alice/Oz readers, seed-by-query counts are descriptive, not independent observations.

Follow-up: [cue-to-mention binding and candidate-set intersection](CUE_BINDING.md).

## Reproduce

```bash
python experiments/kv_ordered_negation.py checkpoints/v08-B-7407.pt checkpoints/schema-swap/alice-1501.pt
python experiments/kv_ordered_negation.py checkpoints/v08-oz-B-7407.pt checkpoints/schema-swap/oz-1501.pt
python experiments/kv_factorized_polarity.py checkpoints/v08-B-7407.pt checkpoints/schema-swap/alice-1501.pt
python experiments/kv_factorized_polarity.py checkpoints/v08-oz-B-7407.pt checkpoints/schema-swap/oz-1501.pt
```

[Original protocol](ORDERED_NEGATION_PROTOCOL.md) · [Follow-up protocol](FACTORIZED_POLARITY_PROTOCOL.md) · [Raw results](../results/ordered-negation/).

Pre-execution protocol SHA-256: `e922bd203c96e2dd85bd5f03040eee625bccb0b2a540bc99ae5f964914004ac8` (locked first attempt), `ea22fb5fd9b644b8f6ed9342837d255646dcdc768a8088df5db44c47640a93f3` (follow-up).
