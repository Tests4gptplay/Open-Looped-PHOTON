# No-Loop 0.6B baseline status

This page tracks the scratch-trained no-Loop line. The pinned comparison is
[Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd),
evaluated on identical token IDs. See [the scoring and readiness protocol](C_TEXT_0P6B_EXTERNAL_BASELINES.md).
Checkpoint hashes and metrics may appear here; model and optimizer files never do.

| Milestone | Verified result | Checkpoint availability |
|---|---|---|
| 20-step initial CPU pilot | 620 scored training tokens; historical held NLL 10.7156 and 10.7790 on its two-book probe | Rebuilt on 2026-12-10, with exact sample, loss, gradient and held-score replay. [Verification](../results/c-text-corpus-scale/pilot-replay-verification.json). |
| 256-update expanded corpus | 32,512 scored training tokens; four-book held NLL 7.5393 | Published raw measurements; this run did not retain weights. [Results](C_TEXT_CORPUS_SCALE_RESULTS.md). |
| 384-update interrupted continuation | 48,768 scored training tokens; last observed four-book held NLL 7.3902 | Local checkpoint was validated before workspace restart but is not currently recoverable. [Incident and replay boundary](C_TEXT_0P6B_WORKSPACE_RECOVERY.md). |
| 1,024-update replay | Running from the verified rebuilt pilot with frozen ordering; target 130,048 scored tokens | New checkpoint and Qwen comparison pending, no claim of parity. |

Update this page only at a verified meaningful checkpoint or comparison. Keep
observed-but-unrecoverable milestones separate from the current live line.
After Qwen evaluation, record absolute loss and perplexity ratio, not a
cross-dataset result. Note whether a checkpoint has an independently checked
private backup before calling it durable.
