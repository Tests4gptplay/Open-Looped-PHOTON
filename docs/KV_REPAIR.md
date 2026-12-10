# RecGen KV write and read candidate

**Status:** opt-in research prototype. The default v0.8-B checkpoints and text generation path are unchanged. This is a synthetic fixed-address retrieval result, not a general long-context language-model benchmark.

## What changed

- The native writer formed its decoder bottleneck before the fourth character arrived. Changing that character left the current K/V slot identical, even in FP64. The accepted-write candidate blends the prediction with a C1/F1 encoding of the completed, observed group before the existing C2/F2 commit.
- The **Direct V** variant adds a normalized embedding residual for the last accepted character into the newly appended value slot. It adds no slots or bytes per slot, preserves old K/V, and does not add Loop rounds. Any full-prefix parity test for this variant must include the same value residual in its reference.
- An opt-in reader uses the model's current hidden state to attend to existing K/V, with no privileged target-slot index. It adds a correction to the 47-way logits. The base weights are frozen. The task-trained reader is not applied to ordinary text generation.

## Results with an independent distractor

The addressed record and distractor appear in randomized order. The distractor value is independent of the answer and is unchanged within each counterfactual pair. The query and address marker are fixed; the held-out test varies the prompt, source position, and distance. The near-end characters are the same in each pair. Training uses lag settings 1 and 4; the lag-32 setting places the record 33–35 blocks before the query. Each evaluation setting has 128 held-out pairs, evaluated across three reader seeds per base.

| Frozen base | Writer | Lag 4 | Lag 32 | Lag 32, swap only target slot and score donor answer | Lag 32, no KV |
|---|---|---:|---:|---:|---:|
| Alice | Accepted blend | 69.9% | 63.5% | 63.5% | 50.0% |
| Alice | Direct V | 98.8% | 99.5% | 99.3% | 50.0% |
| Oz | Accepted blend | 91.9% | 80.5% | 80.3% | 50.0% |
| Oz | Direct V | 99.9% | 99.9% | 99.6% | 50.0% |

Accuracy is greedy top-1 over all 47 characters, not a forced choice between two strings. In a separate lag-32 evaluation with the native local fine state left intact, both the original and the swapped KV led to the correct greedy answer in 99.2% (Alice) and 96.9% (Oz) of inputs for the preselected checkpoint seed. A separate, small writer-only check on held-out book text showed less than 0.0001 nats/character change on either corpus. It did not use the synthetic reader and does not establish general language quality.

**Failed control worth retaining:** when the distractor was always the opposite value, swapping the *whole* cache gave high accuracy even though swapping only the target slot exposed a shortcut: the model could read the distractor and invert it. The independent-distractor test fixes that design flaw. These results do not validate multiple query keys, natural-language retrieval, or longer-loop gains.

## Reproduce from a clean checkout

Requires CPU PyTorch as in the main README. The two small files under [checkpoints/kv-repair](../checkpoints/kv-repair/) are seed-9011 *reader adapters*, not standalone models. Use each with the named v0.8-B base:

```bash
(cd checkpoints && sha256sum -c SHA256SUMS.txt)
python experiments/kv_repair_free_check.py checkpoints/v08-B-7407.pt checkpoints/kv-repair/alice-independent.pt --independent
python experiments/kv_repair_free_check.py checkpoints/v08-oz-B-7407.pt checkpoints/kv-repair/oz-independent.pt --independent

# Retrain three reader seeds; the first prespecified seed is saved.
python experiments/kv_repair_distractor.py checkpoints/v08-B-7407.pt --independent --direct-value --steps 900 --save alice-retrained.pt
python experiments/kv_repair_distractor.py checkpoints/v08-oz-B-7407.pt --independent --direct-value --steps 900 --save oz-retrained.pt
# Omit --direct-value for the matched accepted-blend control.
```

[Unmodified write/read diagnosis](../experiments/open_looped_photon_kv_channel_probe.py) · [Alice final results](../results/kv-repair-independent-alice.json) · [Oz final results](../results/kv-repair-independent-oz.json) · [Alice greedy check](../results/kv-repair-free-independent-alice.json) · [Oz greedy check](../results/kv-repair-free-independent-oz.json) · [Raw results and controls](../results/).

See also [older binding tasks and paired book retraining](KV_REGRESSION.md) for the cross-task regression, including the failed two-key and natural-text promotion checks.
