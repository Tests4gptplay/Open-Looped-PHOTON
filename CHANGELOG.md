# Changelog

## 2026-12-10 — RecGen KV repair (experimental)

- Published the controlled RecGen write/read diagnosis, including the FP32/FP64 check and staged decoder measurements.
- Added an opt-in completed-group writer and direct value residual without adding cache slots, plus a trained KV reader and two seed-9011 adapter checkpoints.
- Added the independent-distractor benchmark, target-slot swap and no-KV controls, real greedy checks, and a writer-only natural-text regression check. Kept the failed opposite-value distractor control so the shortcut is visible.
- Added [the research report and reproduction commands](docs/KV_REPAIR.md), checkpoint checksums, and links in all three READMEs. Default v0.8-B generation, original checkpoints, and Apache-2.0 licensing are unchanged.

## 2026-12-10 — Initial public research snapshot

- Published the runnable v0.4–v0.8 prototypes, four Alice/Oz base checkpoints, and held-out results.
- Added English, Japanese, and Simplified Chinese READMEs, project sponsorship links, and Apache-2.0 licensing for original code and project-trained checkpoints.
