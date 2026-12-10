# Actual width-2 and width-4 C writer experiment

[Preregistered protocol](C_BACKBONE_SCALE_PROTOCOL.md), `c6e351eec979bb0a80f9199391176c81eed304d5`. This is a same-data, same-update **known-address literal-memory** training run from scratch; it does not replace the archived writer, claim equal FLOPs, or test prose ability. All four models used two Loop passes and the same C write transaction; only width changed.

- **narrow:** 43,001 writer and 31,330 readout parameters; 256 float32 K/V bytes per slot; absolute paired gate: not passed.
- **wide:** 159,169 writer and 50,146 readout parameters; 512 float32 K/V bytes per slot; absolute paired gate: not passed.
- **Width advantage decision:** did not meet the preregistered ≥10 point margin in every panel with both seeds improving.

### Held reconstruction

192 original-plus-counterfactual families per book and stratum, averaged over two fixed seeds. The comparison uses the exact same held fixtures from the earlier frozen-writer decision and no held examples in fit. The paired metric requires both exact four-letter reconstructions before and after a one-letter edit.

| Book | Held names | Narrow exact / paired | Wide exact / paired | Paired gain | Wide wrong / zero KV exact |
|---|---|---:|---:|---:|---:|
| The Prince | real | 0.3% / 0.0% | 0.0% / 0.0% | +0.0 pp | 0.0% / 0.0% |
| The Prince | pseudo | 0.0% / 0.0% | 0.0% / 0.0% | +0.0 pp | 0.0% / 0.0% |
| Thus Spake Zarathustra | real | 0.5% / 0.0% | 0.0% / 0.0% | +0.0 pp | 0.0% / 0.0% |
| Thus Spake Zarathustra | pseudo | 0.0% / 0.0% | 0.3% / 0.0% | +0.0 pp | 0.0% / 0.0% |

All pairs saw identical token sequences and minibatch order. Native accepted-state replay and preceding-slot immutability held in all four runs. The new writers optimized only a targeted reconstruction loss over short observed prefixes; results do not isolate training maturity from the chosen objective or justify a claim about performance of a trained 0.6B language model.

[The text-only 0.6B direction, parameter budget and matched Loop/no-Loop evaluation](C_TEXT_0P6B_AND_LOOP_COMPARISON.md) are separate. The next required large-model checkpoint is actual text training, not renaming this compact literal probe.

### Artifacts

Use `experiments/kv_c_backbone_scale_summary.py` on the extracted archive in [results/c-backbone-scale](../results/c-backbone-scale). Checkpoints are experimental, not defaults; SHA-256:
- `narrow-11117.pt`: `fd68cf31cfc8659f5e484c3902d0ccf8134698c22249aa7d99722ed76db306f2`
- `narrow-11141.pt`: `f2a0c68bbe103703468eb5f60426e71d039e2b4ecc63ad40b8d5ed0986f6fb69`
- `wide-11117.pt`: `7b2de253386b6c88dfcbc17ca420cc1ff5f50f834226ab1225cb42fdb763e4f0`
- `wide-11141.pt`: `d505dc2dff9a45480714e391cffa53c1d08cd526273efe457174564645741477`
