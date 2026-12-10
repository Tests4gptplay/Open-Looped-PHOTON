# 0.6B no-Loop training: workspace interruption and replay

## What was observed

- The original CPU experiment reported all 256 updates per arm and its raw metrics are in [the expanded-corpus report](C_TEXT_CORPUS_SCALE_RESULTS.md).
- The subsequent no-Loop 1,024-update run was observed through update 384 (48,768 scored tokens). Its four held-book mean loss was 7.3902 nats/token and the local checkpoint was written and integrity-checked. There is no surviving public raw log or checkpoint for that milestone; this is an operational observation, not a new reproducible benchmark result.
- After a cloud workspace restart on 2026-12-10 (UTC), the training directory, local checkpoints and temporary dependencies were absent. The repository and published result JSON remained available. No separate 0.6B checkpoint has been verified restorable; do not claim the previous cursor resumed. An older small-model backup is not compatible with the 0.6B geometry.

## Recovery

Rebuild the no-Loop step-20 pilot from the frozen source bytes, original seed and official pinned tokenizer, then require exact replay of all saved input hashes, training losses, gradient norms and held scores before starting the expanded corpus again. Subsequent runs must record actual cursor, weights, optimizer and RNG state. Staged evaluation with Qwen3-0.6B-Base remains the first stage; neither a systems smoke test nor earlier raw loss from a different benchmark proves parity. Do not start Loop before the no-Loop gate and independent confirmation.

Git holds source, manifests, reports and measured numbers, not checkpoints. A separate private, independently readable backup is still required to survive loss of the cloud workspace.
