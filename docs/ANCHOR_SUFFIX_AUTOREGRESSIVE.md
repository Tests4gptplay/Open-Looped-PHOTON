# Sequential suffix training on two fresh books

[Protocol](ANCHOR_SUFFIX_AUTOREGRESSIVE_PROTOCOL.md). No changes to the 43,001-parameter writer, visible address, or 0.009 mix. Each fresh book has 192 cue-switch pairs and 576 negative controls. Full pair means both suffixes and both EOS outputs are correct. No ground-truth previous characters at inference.

| Book | Arm | Both exact | Alternate / zero exact pair | All letters | EOS | Next-char gain |
|---|---|---:|---:|---:|---:|---:|
| treasure | intermediate | 50.5% | 0.0% / 0.5% | 67.2% | 95.8% | +0.1174 |
| treasure | parallel-1501 | 59.9% | 0.0% / 0.0% | 73.4% | 96.4% | +0.1266 |
| treasure | seq mean | 55.7% | 0.2% / 0.2% | 70.4% | 94.4% | +0.1177 |
| treasure | 1501 | 55.2% | 0.0% / 0.5% | 70.1% | 94.5% | +0.1149 |
| treasure | 1517 | 55.7% | 0.5% / 0.0% | 70.8% | 95.3% | +0.1181 |
| treasure | 1531 | 56.2% | 0.0% / 0.0% | 70.3% | 93.5% | +0.1200 |
| women | intermediate | 33.3% | 0.5% / 0.5% | 50.5% | 94.8% | +0.0920 |
| women | parallel-1501 | 42.7% | 0.0% / 0.0% | 57.6% | 96.6% | +0.1062 |
| women | seq mean | 37.7% | 0.0% / 0.0% | 54.8% | 93.1% | +0.0960 |
| women | 1501 | 38.0% | 0.0% / 0.0% | 54.9% | 92.7% | +0.0957 |
| women | 1517 | 37.5% | 0.0% / 0.0% | 54.9% | 93.8% | +0.0964 |
| women | 1531 | 37.5% | 0.0% / 0.0% | 54.4% | 93.0% | +0.0960 |

**Precommitted 70% paired target: not met**. The mean and the prespecified seed 1501 must meet it in both books. All paths left the no-evidence controls unchanged. A single-seed parallel arm is a matched data/update diagnostic, not three-seed evidence.

Raw reports: [intermediate](../results/anchor-suffix-autoregressive/intermediate.json), [parallel-1501](../results/anchor-suffix-autoregressive/parallel-1501.json), [1501](../results/anchor-suffix-autoregressive/1501.json), [1517](../results/anchor-suffix-autoregressive/1517.json), [1531](../results/anchor-suffix-autoregressive/1531.json).

The matched-data parallel continuation outperformed the sequential residual in both books and also stopped correctly more often. Do not attribute improvements to autoregression or increase this recurrent branch. Keep the [matched parallel checkpoint](../checkpoints/anchor-suffix-intermediate/parallel-expanded-1501.pt) as a frozen experimental prior, not an upgraded opt-in. A zero-init unit check gave bit-identical prior logits on 64 captured inputs, with either self-fed or teacher history. The recurrent head had 193,452 total and 108,197 trainable parameters.
