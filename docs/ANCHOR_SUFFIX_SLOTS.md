# Absolute slot reconstruction on two fresh books

[Protocol](ANCHOR_SUFFIX_SLOTS_PROTOCOL.md). No changes to the 43,001-parameter writer, visible address, or 0.009 mix. Each fresh book has 192 cue-switch pairs and 576 negative controls. Full pair requires both suffixes and both EOS outputs. Direct absolute character evidence comes from the two committed slots, not text labels.

| Book | Arm | Both exact | Alternate / zero exact pair | All letters | EOS | Next-char gain |
|---|---|---:|---:|---:|---:|---:|
| dracula | prior | 53.1% | 0.0% / 0.5% | 68.0% | 97.4% | +0.1196 |
| dracula | slot mean | 66.8% | 0.0% / 0.2% | 80.4% | 99.7% | +0.1597 |
| dracula | 1501 | 65.6% | 0.0% / 0.0% | 79.9% | 99.7% | +0.1593 |
| dracula | 1517 | 68.8% | 0.0% / 0.5% | 81.8% | 99.5% | +0.1623 |
| dracula | 1531 | 66.1% | 0.0% / 0.0% | 79.4% | 99.7% | +0.1576 |
| time_machine | prior | 65.6% | 0.0% / 0.5% | 74.7% | 97.4% | +0.1300 |
| time_machine | slot mean | 77.8% | 0.0% / 0.2% | 85.3% | 99.6% | +0.1546 |
| time_machine | 1501 | 77.6% | 0.0% / 0.0% | 85.9% | 99.7% | +0.1548 |
| time_machine | 1517 | 78.1% | 0.0% / 0.5% | 84.9% | 99.2% | +0.1537 |
| time_machine | 1531 | 77.6% | 0.0% / 0.0% | 85.2% | 99.7% | +0.1552 |

**Precommitted 70% paired target: not met**. The mean and the prespecified seed 1501 must meet it in both books. All paths left the no-evidence controls unchanged.

Raw reports: [prior](../results/anchor-suffix-slots/prior.json), [1501](../results/anchor-suffix-slots/1501.json), [1517](../results/anchor-suffix-slots/1517.json), [1531](../results/anchor-suffix-slots/1531.json).

Literal-position supervision helps substantially on the same held inputs, unlike the extra recurrence. The frozen prior goes from 53.1%/65.6% to 66.8%/77.8% paired exact on Dracula/The Time Machine. The remaining errors are concentrated in character content, rather than EOS. An independent direct inverse check on 2,784 two-slot windows per book recovers 85.8%/86.2% of individual characters but only 33.6%/34.5% of all eight characters together. That does not prove the remaining errors are information-theoretic loss; this inverse is a finite trained reader.

Do not promote at this milestone: one book remains below 70%. Keep the [seed-1501 literal inverse](../checkpoints/anchor-suffix-intermediate/literal-slots-1501.pt) and [diagnostic](../results/anchor-suffix-slots/literal-holdout.json). The next run keeps the exact writer and inverse architecture and compares more steps alone to more steps with broader observed text.
