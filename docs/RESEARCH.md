# Research status and reproduction

## Design and evidence

- **Fixed-prefix loop.** The two-level bottom-up and top-down paths share weights across rounds. The loop state uses masked reconstruction feedback, separate from RecGen. See [the fixed-point argument](FIXED_POINT.md).
- **Streaming path.** Training and generation use the same prediction and acceptance functions. Training supplies the observed token only after its logit is computed. After each complete four-token meta-context, the decoder bottleneck passes through the original top-level chunker and commits one KV slot. Temporary queries do not install KV.
- **Boundary bridge.** A and B have equal parameter counts. B feeds the previous accepted character into the first query of each fine chunk; A uses the original zero slot. With identical weights and accepted tokens, the direct change is confined to those positions and leaves the top-down bottleneck and committed KV unchanged.
- **Held-out evaluation.** The 12,373-parameter character models used 400 steps per arm and seed; within a pair the data order and initialization matched. On Alice the three-seed mean NLL improved from 2.8053 to 2.5761 nats/character. On Oz it improved from 2.6594 to 2.4547. Bigram reference values were 2.4276 and 2.3144. Alice-trained weights evaluated on the Oz windows without adaptation: 2.6697 versus 2.4617. Free samples are still fragmentary.
- **KV and reconstruction are separate checks.** With the Alice B checkpoint on a 2,048-character prefix, the growing top-level KV held 512 slots, or 65,536 tensor bytes in CPU FP32. Sixteen generated characters added four slots, or 512 bytes. Across three prompt lengths the maximum top-state difference against full F2 recomputation over the **same summaries** was 4.77e-7. This is storage accounting and numerical equivalence, not peak memory, speed, or full HierGen parity. Single-boundary replacements with encoder-produced states gave bottleneck cosine 0.384–0.406; all twelve immediate top-1 choices matched despite the state difference. This is not a long-rollout fidelity result.

We have not run a matched benchmark against [OpenPHOTON](https://github.com/nj-1015/OpenPHOTON). That project uses Qwen subword tokens and staged distillation; its reported perplexity cannot be directly compared with character cross-entropy from these runs. Its cache entry counts also are not directly comparable with this prototype's measured tensor bytes.

## Datasets

| Book | Source | SHA-256 | Split |
| --- | --- | --- | --- |
| Alice | [Project Gutenberg #11](https://www.gutenberg.org/ebooks/11) | `01b38ea4c710a84bc18d0bd41271a5a1a92b94e97b2812f4dece97d4a694725e` | Train I–X; test XII; XI unused |
| Oz | [Project Gutenberg #55](https://www.gutenberg.org/ebooks/55) | `969bffab7740d4d8a0bac332d78bd0152ad4a40a2efc52f06c74a9bb6120be75` | Train I–XVIII; test XXI–XXIV; XIX–XX unused |

Each test has 256 windows of 21 characters (13 observed, 8 scored). Exact training windows are excluded. Gutenberg lists both texts as public domain in the USA. Raw text files are not bundled here.

## Reproduce

Use the dependencies in the main README and execute from the repository root:

```bash
curl -fL https://www.gutenberg.org/cache/epub/11/pg11.txt -o alice-pg11.txt
curl -fL https://www.gutenberg.org/cache/epub/55/pg55.txt -o oz-pg55.txt
python experiments/looped_photon_v08_boundary_bridge.py alice-pg11.txt --arm B --seed 7407
python experiments/looped_photon_v08_oz_replication.py oz-pg55.txt --arm B --seed 7407
python experiments/looped_photon_v08_oz_replication.py oz-pg55.txt --transfer alice-pg11.txt checkpoints/v08-A-7407.pt checkpoints/v08-B-7407.pt
python experiments/open_looped_photon_recgen_metrics.py oz-pg55.txt checkpoints/v08-B-7407.pt
```

Run A with `--arm A`; repeat with seeds 7417 and 7433 for the paired average. The portable checkpoints are the first prespecified seed, not the best result. [Raw JSON](../results/) records held-out metrics, failure-sensitive stream assertions, and samples. [Checksums](../checkpoints/SHA256SUMS.txt) cover the published checkpoints.

## Experimental RecGen KV repair

See [the dedicated report](KV_REPAIR.md) for the FP64 diagnosis, completed-group value write, learned reader, failure controls, and synthetic retrieval results. The default character model above is not replaced.

See also [older binding tasks and paired book retraining](KV_REGRESSION.md) for the cross-task regression, including the failed two-key and natural-text promotion checks.
