# C baseline for marked retrieval

**Use C for new marked-key retrieval experiments.** The default is the v0.8-C accepted-blend writer, fixed at two internal Loop passes, paired with its matched 3,300-update reader. The default checkpoint uses existing seed 8441 for reproducibility; it is not a new training run or a newly selected best seed. The [manifest](../checkpoints/marked-retrieval-baseline.json) pins the writer and reader. The CLI verifies both hashes and the reader-to-writer pairing before inference.

On the 40-character held panels from *Crime and Punishment* and *War and Peace*, C achieved 99.7% joint complete recovery on each book versus 0% for B, averaged over three seeds. Joint success requires exactly recovering the original and all three one-field edits, plus responding correctly when the query changes. See the [full results, controls and 64-character scores](BC_MATCHED_READER_EXTENSION_RESULTS.md).

## Run it

Python 3.12 and CPU PyTorch 2.10 were used for verification. From the repository root:

```sh
python experiments/retrieve_marked.py --prompt examples/marked-retrieval.txt
python experiments/retrieve_marked.py --prompt examples/marked-retrieval-missing.txt
python experiments/retrieve_marked.py --arm B --prompt examples/marked-retrieval.txt
```

The first C example recovers `aeo.` from pair start 1 (zero-indexed). The missing-key example selects the learned null route (`pair_start: null`) and generates a period first. The JSON `generated` field shows all four unconstrained greedy steps, including any tokens after the first period. B is a comparable research control, not a fallback when C fails.

The input is the exact character stream in the prompt file. In this assay a record such as `:2;a eo ` occupies two four-character KV slots. The suffix ` ?2?` asks for the value keyed by 2. Supported query digits are 2, 4, 6 and 8. Input length must align to four-character groups; only the 40- and 64-character assay contexts have measured performance. The reader sees the visible query digit and committed KV, not a raw-text lookup table, a supplied source address, or the answer.

## Scope

This is the default **for marked retrieval**. It does not change the ordinary text generator (`experiments/generate.py`), the architecture, existing weights, or the original writer-only C entry point. This does not establish native-continuation or general language-model superiority. For follow-up comparisons, start with the manifest-pinned C writer+reader and name any deliberate changes in the experiment protocol.

CLI regression: `python -m unittest discover -s tests -p test_marked_retrieval_baseline.py`.

The entry point also reproduced the archived routes and emitted sequences exactly on all 3,584 compared rows: both arms at seed 8441, both widths, all seven conditions from the *Crime and Punishment* evaluation. [Replay record](../results/marked-retrieval-baseline/replay.json).
