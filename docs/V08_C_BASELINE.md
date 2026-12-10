# v0.8-C: named accepted-blend baseline

The default for subsequent **marked-key retrieval** is the paired C writer and trained reader in the [marked retrieval baseline](MARKED_RETRIEVAL_BASELINE.md). This document describes the original writer-only baseline; it remains available unchanged.

**C is an opt-in, writer-only research baseline, not the default.** B and C use identical 43,001-parameter backbone tensors from the [existing pinned bundle](../checkpoints/natural-top2-width/natural-top2-16-1501.pt) (SHA-256 `78445346339fb1893acedf064dd8ecdeb4ad23d45f01c231af5a1932eba70244`). Do not use the extra reader in that bundle for this baseline. No duplicate weights, new parameters, permanently allocated extra slots or alternate generation default.

- **B:** commit the already predicted bottleneck at the boundary, before it could observe the final accepted character.
- **C:** at accept time, encode the fully observed completed group and blend it .5 with the predicted bottleneck before the existing coarse commit. Keep the existing local predicted fine continuation; preserve prior K/V. This names the exact accepted-blend policy already used in the experiments, it does not introduce another implementation.
- **No trained readout in C:** broader lexical/semantic routing and literal-position decoding remain separately tracked training arms. The current writer-frozen study uses the same accepted-blend implementation before and after naming the C baseline; no halfway switch or interpretation of readout improvement as an increase in backbone capacity.

## Run and verify

CPU PyTorch 2.10.0, from repository root:

```bash
python experiments/looped_photon_v08_c.py --self-check
python experiments/looped_photon_v08_c.py --arm C --prompt prompt.txt --new-chars 32
python experiments/looped_photon_v08_c.py --arm B --prompt prompt.txt --new-chars 32
```

The explicit C entry point produces the same K/V and logits as the already tested experimental blend writer. The [runtime check](../results/v08-c/contract.json) verifies 81 identical backbone state tensors, four final-character branches, exact predict/accept replay, future-token causality, and immutability of all older slots. B produces identical K/V for two different accepted last tokens in those branch checks; C changes only the new slot. Short generation is a runtime smoke test, not evidence of high-quality language generation. [Controlled full-value localization](FULL_VALUE_LOCALIZE.md) and [natural true-slot transfer](NATURAL_BLEND_TRANSFER.md) supply the separate evidence for choosing this baseline. Neither establishes default promotion.

[Continued literal-position readout training on C](ANCHOR_SUFFIX_SLOTS_EXPAND.md) is available as a separate research checkpoint; C itself still does not attach a reader.

[The fixed-two-pass end-to-end B/C comparison](BC_FIXED_LOOP.md) did not establish a natural continuation winner. C remains a writer baseline, not the default.
