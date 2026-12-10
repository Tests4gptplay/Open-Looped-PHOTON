# Should accepted-blend become the default?

**Keep accepted-blend opt-in; do not promote it as the default.** The actual committed-block repair is intact, but at least one preregistered quality or runtime condition failed. This is a decision for these corpora and this matched adaptation budget, not a general verdict about all cache writers.

The [controlled repair](ACCEPT_WRITE_FACTORIZATION.md) shows that re-encoding an accepted group lets its final character affect the committed cache. This page tests the corrected **blend-only** writer on ordinary held-out text. No tail embedding residual, extra retrieval head, or Top-2 routing is enabled. Both arms stream from empty and use the same accepted training windows, endpoint and optimizer. Each pair starts from identical pinned B weights; these are fine-tunes, not independent pretraining. The prefix is forward-only and loss gradients run through the last eight characters.

## Primary and secondary results

Cross-entropy in nats per character; lower is better. Delta is blend minus native.

| Book | Prefix | Native CE | Blend CE | Blend − native by seed | Mean delta |
|---|---:|---:|---:|---|---:|
| Alice | 24 | 2.6208 | 2.6215 | -0.0010, +0.0006, +0.0025 | +0.0007 |
| Alice | 64 | 2.5355 | 2.5355 | -0.0002, +0.0001, -0.0001 | -0.0001 |
| Alice | 112 | 2.5107 | 2.5104 | -0.0006, +0.0006, -0.0009 | -0.0003 |
| Oz | 24 | 2.4986 | 2.4981 | -0.0015, +0.0001, -0.0001 | -0.0005 |
| Oz | 64 | 2.4315 | 2.4308 | -0.0006, -0.0007, -0.0009 | -0.0007 |
| Oz | 112 | 2.4900 | 2.4878 | -0.0014, -0.0044, -0.0007 | -0.0022 |

### Frozen weights and latency

- **Alice:** without adapting the original weights, primary CE is 2.5604 → 2.5605. Sequential CPU batch-1 accept/predict is 5.081 → 5.145 ms/character (+1.3%).
- **Oz:** without adapting the original weights, primary CE is 2.4736 → 2.4735. Sequential CPU batch-1 accept/predict is 5.297 → 5.267 ms/character (-0.6%).

### Gate accounting

- **Alice:** all primary seeds improve: fail; primary gain >=0.01: fail; secondary no >0.02 regression: pass; latency overhead <=10%: pass; stream contracts: pass.
- **Oz:** all primary seeds improve: pass; primary gain >=0.01: fail; secondary no >0.02 regression: pass; latency overhead <=10%: pass; stream contracts: pass.

Each seed saw the same sampled minibatches in both arms, checked by a hash of ordered starts and prefix sizes. All checkpoints were checked for accepted writes, stale-rejection and greedy replay. Holdouts follow the original chapter boundaries. Measured CPU times are from warmed, sequential batch-1 repeated accept/predict blocks at prefix 64, not the user's hardware or a universal latency estimate. The gate addresses this small character model and locked corpora; it does not claim a broader performance verdict.

## Reproduce

Use the repo's pinned Project Gutenberg `alice.txt` and `oz.txt` editions.

```bash
for b in alice oz; do
  w=checkpoints/v08-B-7407.pt
  [ "$b" != oz ] || w=checkpoints/v08-oz-B-7407.pt
  for s in 1501 1517 1531; do
    for m in native blend; do
      python experiments/accept_blend_promotion.py "$b" "$b.txt" "$w" --seed "$s" --policy "$m"
    done
  done
  python experiments/accept_blend_promotion.py "$b" "$b.txt" "$w" --timing
done
```

[Preregistered protocol](ACCEPT_BLEND_PROMOTION_PROTOCOL.md) · [Raw runs and summary](../results/accept-blend-promotion/). The existing default remains unchanged.
