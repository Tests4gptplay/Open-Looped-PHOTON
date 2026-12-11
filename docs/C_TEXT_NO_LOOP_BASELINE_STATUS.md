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
| 16-update recovery checkpoint | 2,032 scored expansion tokens after the 20-step pilot; four-book held NLL 9.8345 | Independently reopened with optimizer step 36; 2,421,543,903 bytes; SHA-256 `1a8392fe37057f2e905503257c7a48d918e5c69fb7925d9f5124f997e7ac43fd`. Local only; no off-machine backup. |
| 64-update recovery checkpoint | 8,128 scored expansion tokens after the pilot; held NLL 8.4408 on the same four books | Verified and used to resume training; SHA-256 `2f582ad6f185f9b4a662b8fe35812531773d4fa12b16c4087c18b3cc1c67761b`. Local only; no off-machine backup. |
| 96-update recovery checkpoint | 12,192 scored expansion tokens; four-book held NLL 7.9296 | Reopened independently and optimizer cursor matched. SHA-256 `0f3e03fa80e50e67db0bedb19579068d9f40019b77b02db665b157c7e5915f7b`. No off-machine backup. |
| 128-update recovery checkpoint | 16,256 scored expansion tokens; four-book held NLL 7.7844 | Digest and reload checked by the training runner; SHA-256 `62c6b9a9f0f8ad564f3c052e3150fbb8041d384fe1d1eada5a6f762d738aa0b2`. Local only. |
| 192-update recovery checkpoint | 24,384 scored expansion tokens; four-book held NLL 7.6242 | Independently reopened; inputs, losses and gradient norms matched through the interrupted update 184. Original SHA-256 `27dfde06e27ed7e8214269bed8cc3c38fc7361067c51282e89ef128018cdfb6d`; not available after the next rollback. Replayed from update 176 and independently reopened: `655298864940635ad3657285300cf500c10a9905279ac43e9e906568269495bf`, identical four held-book means. Local only. |
| 256-update recovery checkpoint | 32,512 scored expansion tokens; four-book held NLL 7.5393, reproducing the earlier 256-update result | Verified by the runner after a second recovery from update 176; SHA-256 `93c885e215f1f84b67ddab36d6d8ea1e4de0aa6d0c937ec3341c07e951e393a3`. Local only. |
| 384-update rebuilt checkpoint | 48,768 scored expansion tokens; four-book held NLL 7.3902, matching the previously observed value | Independently verified checksum, reload, and optimizer cursor. New serialized checkpoint SHA-256 `2ad36776f01f9867c6a6affd1894b44437a3802b5274abe304c983f29c93cf54`; not the lost historical file. No off-machine backup. |
| 512-update checkpoint | 65,024 scored expansion tokens; four-book held NLL **7.2886**, down 0.1016 from update 384 | Independently verified checksum, reload and optimizer cursor. SHA-256 `7cea2b542031cac13eaa679ceae1ef4696a898511f86097784b5a2e978d9ed98`. Local only; private backup not yet verified. |
| 768-update checkpoint | 97,536 scored expansion tokens; four-book held NLL **7.0961**, down 0.1925 from update 512 | Verified by the checkpoint runner. SHA-256 `8f6210343c41d55fbd8872433680f4f5557f05f45aae6a9418de6bcc3ece2e6b`; local only. |
| 1,024-update checkpoint | 130,048 scored expansion tokens; four-book held NLL **6.9655** | Independently verified checksum, reload and optimizer cursor; SHA-256 `21774cb8205339d96aacb042ce374b548ca1a6a80e486ba75ddeed915e5d300c`. Local only. |

The first persistent replay stopped with 40 updates in the trace and no new
weights; the underlying interruption cause is unverified. The restart reached
and verified update 64. The next segment stopped with 88 updates in the trace;
the execution connection was lost, and only update 64 was sealed. Resumed from
that checkpoint and now seal every 16 updates throughout. This changes only
checkpoint cadence, not the model, sample order, optimizer, or learning rate.
When the process next stopped at trace update 92, resumed from sealed update 80.
The new update-96 checkpoint reproduces all input hashes, losses, and gradient
norms through update 92 exactly; progress after 92 is new.

The 6,144-update manifest has been regenerated and checked: the first 1,024
training windows, source hashes, and all holdouts are identical. It is a
prepared budget, not a claim that those updates have been trained.

| 1,536-update checkpoint | 195,072 scored expansion tokens; four-book held NLL **6.7279** and PPL ratio **23.99×** vs Qwen | Runner checksum and reopen passed. SHA-256 `662502d6f88cb7bc52645a9e417d6c7f2c41e84177288e279406122ea5ff6c97`; workspace only. |
| 2,048-update checkpoint | 260,096 scored expansion tokens; four-book held NLL **6.5852** and PPL ratio **20.80×** vs Qwen | Runner checksum and reopen passed. SHA-256 `2953bdb5b8dac69c3f362e2570d60539d8262f7e8b7ae719f8c1ca49d624cd76`; workspace only. |

### Latest verified recovery state (2026-12-11 01:26 UTC)

A later reset returned the workspace to sealed update 176 again. Training
restarted and the new recovery entry point independently verified the live
update-208 checkpoint (SHA-256
`b43a6ebf4bc90a60835526b3f4cfc93ee310a5b9b7c550d47f284629a4e8d587`),
including the optimizer cursor, at 01:26 UTC. Its most recent evaluation is
update 192, NLL 7.6242. Update 2,048 and the Qwen figures below are real
historical evaluations, not restorable weights currently on this workspace.

The [recovery procedure and frozen training settings](C_TEXT_0P6B_WORKSPACE_RECOVERY.md)
are enough to rerun the baseline against its published checks. No weights are
uploaded; full resets require replay, not instant restore.

### Earlier workspace availability notes

A later workspace attachment returned the older sealed update-176 checkpoint,
not the previously verified update-1,024 or update-1,040 restorable files.
Their measurements and digests are historical and remain valid; those files
are not currently accessible. The same no-Loop schedule restarted from the
available update-176 checkpoint. Update 1,024 has since been rebuilt and
independently reloaded, with the four published book means exactly reproduced.
The new serialized checkpoint SHA-256 is
`28d20ea5c61ed6bd76f6770b02db317ea68ec26580856ee25da51861f12e2866`.
Append-only continuation resumed from it. No off-workspace backup was confirmed.

### Matched comparison at 1,024 updates

On the identical 64 frozen windows (8,128 scored token IDs), scratch Text C had
NLL **6.9655** (PPL **1,059.47**) and the pinned Qwen3-0.6B-Base reference had
NLL **3.5501** (PPL **34.82**). The pooled PPL ratio was **30.43×**; none
of the four books met the 1.15× per-book threshold. The reference's official
weight SHA-256 and exact held token IDs were checked before scoring. See the
[raw reference windows](../results/c-text-corpus-scale/qwen3-0p6b-base-64-windows.json)
and [matched scores](../results/c-text-corpus-scale/qwen3-0p6b-base-vs-r0-update1024.json).

This is a readiness check, not an architecture-only comparison: the scratch
checkpoint has 130,048 scored expansion tokens plus the initial pilot, while
the reference is pretrained. The independent readiness set remains untouched.
The 6,144-update continuation retains the first 1,024 windows and identical
holdouts; Loop training has not started.

An [update-1,536 follow-up](../results/c-text-corpus-scale/qwen3-0p6b-base-vs-r0-update1536.json)
on the same 64 windows lowered the Text C NLL by 0.2377 and the PPL ratio
from 30.43× to 23.99×. All four books still exceed the readiness threshold.
The original Qwen window scores were reused only after verifying the complete
append-only manifest relationship and exact holdout identity.

The [update-2,048 follow-up](../results/c-text-corpus-scale/qwen3-0p6b-base-vs-r0-update2048.json)
further lowered NLL to 6.5852 (Qwen still 3.5501). The PPL ratio is 20.80×,
with zero of four books meeting the per-book threshold. Training exposures
remain very different; this is not evidence of architectural inferiority.

Manifest reproduction: run `experiments/c_text_corpus_scale.py freeze` with
the frozen source records and `--steps 1024` (the default 16 windows per book).
Expected manifest SHA-256: `08d271485bb7bd93068627029e643364524ff732e55710dbbc4b45961eaf3596`.
The append-only 6,144 manifest SHA-256 is
`25486b023c9c3d2adeaeadd9c2973ff258031a2b6b3b51454b339c00b1db3b64`.

Update this page only at a verified meaningful checkpoint or comparison. Keep
observed-but-unrecoverable milestones separate from the current live line.
After Qwen evaluation, record absolute loss and perplexity ratio, not a
cross-dataset result. Note whether a checkpoint has an independently checked
private backup before calling it durable.
