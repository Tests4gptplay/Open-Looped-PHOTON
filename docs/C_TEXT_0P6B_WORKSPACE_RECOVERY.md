# Restore the no-Loop 0.6B CPU baseline

The baseline is **rebuildable from source and frozen inputs**, not backed up as
weights. Use the [rolling baseline](C_TEXT_NO_LOOP_BASELINE_STATUS.md) to
distinguish measured historical milestones from the last weights seen on disk.
A matching checkpoint can resume directly. After complete loss of the work
directory, recovery means replaying training from the seeded pilot, not
downloading the original weights. Rebuilt checkpoints may have different file
hashes despite identical training and evaluation values.

## Rebuild after a complete reset

From the repository root, on Linux with Python 3.12, a compatible CPU and enough
space for the old and new model checkpoints during replacement:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.10.0+cpu'
python -m pip install 'tokenizers==0.22.1' 'numpy==2.5.5'

W="$PWD/no-loop-local"
python experiments/c_text_no_loop_recover.py prepare --workdir "$W"
python experiments/c_text_no_loop_recover.py train --workdir "$W" --until 2048
python experiments/c_text_no_loop_recover.py verify --workdir "$W"
```

Keep the work directory out of Git. Only one trainer should use it. The
entry point downloads public source files if absent, rejects changed source
bytes, freezes both manifests against the published SHA-256 values, and
checks the rebuilt pilot against its published inputs, losses, gradient norms,
and both held evaluations. The optimizer and RNG are carried forward in the
checkpoint. Each batch of 16 updates publishes a checksum and recovery cursor.
Use the same `train` command on a surviving work directory to resume from its
verified cursor; a torn or mismatched checkpoint is rejected rather than silently
counted. Preserve suspect files and use a fresh directory if no seal matches.
The command makes no remote writes and does not upload or publish any weights.

## Effective baseline configuration

| Setting | Value |
|---|---|
| Model | Text C, 604,438,528 unique parameters, FP32 CPU, no Loop (0 refinements) |
| Pilot | Seed 14017, 20 steps on frozen inputs; check [published raw pilot](../results/c-text-cpu-scale-pilot/r0.json) |
| Expansion | Context 128, 127 scored tokens/update, one fixed window/update |
| Optimizer | PyTorch Adafactor, learning rate 0.002; global grad clip 2.0 |
| Runtime | PyTorch 2.10.0+cpu, tokenizers 0.22.1, 8 compute threads, deterministic algorithms |
| Training ordering | Seed 488193. 6,144-update manifest appends to the exact 1,024 prefix. Change takes effect after update 1,024; model/optimizer/LR/holdouts unchanged. |
| Holdout | Same fixed 64 windows across four books, 8,128 scored tokens, eval seed 827410 |
| External reference | Qwen3-0.6B-Base revision `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`, [verified fixed reference scores](../results/c-text-corpus-scale/qwen3-0p6b-base-64-windows.json) |
| Gate | Overall PPL ratio ≤1.10 and at least 3/4 books ≤1.15, then independent validation. No Loop starts automatically. |

At evaluation milestones, the runner verifies any available published held-book
means before making a new same-window comparison. A CPU or library change that
breaks exact replay must be logged as a different run; it is not silently treated
as the same baseline. The holdout is not used for optimizer updates.

## What recovery has actually verified

- Running direct replay on the Dot CPU rebuilt the 20-step pilot exactly and
  reproduced the four published held-book means at update 1,024 on a second run.
  The first extended run went on to the independently reported update-2,048
  comparison. The [latest evaluation data](C_TEXT_NO_LOOP_BASELINE_STATUS.md)
  remain published across workspace resets.
- After the most recent rollback, the available checkpoint was update 176. The
  continuation was restarted from there.
- The new entry point was checked on that live recovery: 22 source digests
  passed, clean manifest output reproduced both expected hashes, the existing
  rebuilt pilot reloaded and matched the published trace and both holdouts, and
  the entry point verified the update-208 checkpoint digest, optimizer cursor
  and evaluation cursor. A separate full training run via the new entry point
  was not started alongside the active trainer.

## Explicit CPU thread change (2026-12-11)

The reference replay still defaults to eight compute threads. To switch from an
existing sealed checkpoint, choose six logical CPUs allowed by the current host:

```sh
taskset -c 0-5 python experiments/c_text_no_loop_recover.py train \
  --workdir "$W" --until 6144 --threads 6 --allow-thread-transition
```

To reproduce the observed transition from an empty workspace, first rebuild
through update 176 with the default eight threads. The transition does not
change the model, optimizer, RNG or data order, and records both thread counts
and the checkpoint boundary. Floating-point reductions may differ. Treat this
as a separate numerical continuation; do not replace published eight-thread
results with scores from this run.

The live transition resumed at 176, scored the same held windows at 192 and
sealed the new checkpoint. The first 16 steps had a 4.56 s active median, versus
4.07 s for the preceding eight-thread block on different updates. That is not a
controlled speed comparison. The held NLL means differed by up to 0.000028.
No model weights were uploaded.
