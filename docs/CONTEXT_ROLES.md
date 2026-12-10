# Context-conditioned field roles without per-record delimiters

[Protocol fixed before scoring](CONTEXT_ROLES_PROTOCOL.md). This experiment addresses the previous composite-key model's dependence on a delimiter **inside each record**. It adds a separate contextual schema, not unrestricted natural text.

## Training and test conditions

Each episode uses the same 16-character alphabet, randomly partitioned by the first 16 observed characters into four ordered groups of sizes 3/3/5/5. These header groups supply examples for key part 1, key part 2, value and distractor. Every four-character record is unmarked, contains one member of each role, and has its fields permuted. Values are sampled independently of keys; unused keys supply intervening records. Header token positions are known, whereas positions in an individual record are not.

The parser scores all four tokens against the observed header and makes a one-to-one assignment. It is trained from synthetic per-field labels; weights are not updated on evaluation. The small MLP compares observed token embeddings with 16 header embeddings, optionally with a matrix of exact token equality. In the learned path, it sees no generated field labels, correct-value targets, or record slot indices. The oracle is deliberately hand-coded from header group membership; it is not used at inference in the learned arm. The blind parser is trained without equality or similarity (the frozen language model still sees the true header). The wrong-header condition changes only the pointer's header to a different episode, keeping the original sequence and frozen backbone unchanged.

Two frozen v0.8-B bases, CPU FP32. Each parser condition has three training seeds; the preselected parser seed 1501 is used for end-to-end tests. Per base, the same reader is trained once on oracle-encoded synthetic records and shared unchanged across all parser evaluations. Training: 384 distinct random headers, even record permutations, delay setting 3. Test: 96 fresh headers disjoint from training, odd permutations, delay setting 10. Each test has 384 greedy answers over all 47 characters; a held-out subset of four keys may be queried in any of four different ways without using a slot index. None of the correct answer tokens is passed into generation.

The writer still makes one append per accepted complete record, with unchanged slot width and no edits to historical K/V. The experiment does retain the 16 observed header token IDs as extra parser state; no claim is made about unchanged end-to-end memory cost. A target swap writes from a counterfactual accepted record and substitutes just that resulting slot; the irrelevant substitution and no-KV cases are separate.

## Results

Values are Alice / Oz. All-fields parsing is the mean across three seeds. End-to-end retrieval uses the preselected seed only, with the same reader for every row. “Target pair” requires a correct original prediction and a correct prediction after replacing only the addressed slot.

| Parser input | All four roles correct | Greedy retrieval | Target pair correct | Irrelevant-slot swap leaves answer unchanged |
|---|---:|---:|---:|---:|
| Hand-coded header oracle | 100% / 100% by construction | 98.96% / 98.44% | 97.92% / 96.35% | 100.00% / 99.48% |
| Learned, equality + similarity | 100.00% / 100.00% | 98.96% / 98.44% | 97.92% / 96.35% | 100.00% / 99.48% |
| Learned, embedding similarity only | 91.56% / 91.67% | 90.89% / 91.15% | 85.94% / 85.16% | 100.00% / 99.48% |
| Learned, no header features | 4.97% / 5.27% | 10.16% / 9.38% | 2.34% / 3.39% | 90.89% / 91.67% |
| Matched parser, wrong header (one seed) | 4.04% / 3.84% | 12.50% / 11.46% | 2.86% / 3.39% | 89.84% / 89.58% |

With no KV the comparison was **6.77% / 7.03%** full-vocabulary answer accuracy. Irrelevant-slot invariance alone is not useful if answers are usually wrong. Matching a header through equality was sufficient to reach the hand-coded writer's test performance. Using embedding similarity without exact equality still beat the blind control substantially, but had measurable role and retrieval errors.

**Supported:** an unmarked record can be parsed using observed contextual schema on held-out symbol assignments and position permutations, after synthetic field-label supervision. **Not supported:** discovering role semantics from unlabeled natural text, learning an unknown header grammar, removing the four-character record boundary, or improving natural-language generation. The default model is unchanged. An informative next test would replace the grouped header with a few irregular demonstrations, randomize their presentation order, and see whether role induction still works without giving the parser fixed header groups.

## Run

From a clean checkout after installing the CPU PyTorch dependencies:

```sh
(cd checkpoints && sha256sum -c SHA256SUMS.txt)
python experiments/kv_context_roles.py checkpoints/v08-B-7407.pt --load checkpoints/context-roles/context-alice.pt
python experiments/kv_context_roles.py checkpoints/v08-oz-B-7407.pt --load checkpoints/context-roles/context-oz.pt
# Full parser training and controls:
python experiments/kv_context_roles.py checkpoints/v08-B-7407.pt --save context-alice-retrained.pt
python experiments/kv_context_roles.py checkpoints/v08-oz-B-7407.pt --save context-oz-retrained.pt
```

The saved adapters contain the preselected match parser and reader, not standalone language models. The loader checks the base checkpoint hash and evaluates 24 new contexts not used in the main test. [Raw results and fresh-load checks](../results/context-roles/).
