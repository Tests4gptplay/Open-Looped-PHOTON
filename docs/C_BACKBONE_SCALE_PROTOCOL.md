# Matched small and wider C writers for the literal cache objective

Neither the small nor widened reader passed the [frozen-writer gate](C_LITERAL_TRANSFER_PROTOCOL.md). A bigger reader is not a bigger language model. This companion experiment actually widens the C writer, maintaining the same accepted-group blend, group size four, native recurrence and two Loop passes. The existing C writer and the default marked readout remain untouched.

- Compare two freshly initialized C writers, width 2 and width 4, with exactly the same seeds (11117, 11141), observed inputs, token count, batch order, regularization and 480 AdamW optimizer updates. Both fit the same known-address literal reconstruction objective, from scratch, with the same 96-wide decoder design. Decoder input size follows writer KV width; report both parameter counts and actual KV bytes. The end-to-end gradient flows through accepted writes. This is an exploratory causal width comparison; it is neither an extension of the published C checkpoint's optimization trajectory nor a training-compute-matched scaling-law result.
- The same 7,168 random fit names are represented once each in 32-character observed prefixes cut from the fixed story carriers, with the original within-group offset preserved. Reuse the exact same precommitted 96-character held families in The Prince / Thus Spake Zarathustra and evaluate at known positions without raw text or labels at inference. These panels previously triggered the scale decision; they are separately held from training but not a newly blinded test.
- Preserve the original absolute criterion: each panel must clear 60% pair exact with ≥90% conditional irrelevant-edit stability and ≤2% each wrong-address/zero-KV exact. Require both seeds to pass each panel. For a practical width improvement, require ≥10 points mean pair-exact improvement per book and stratum, each seed positive. Record outcomes even if width fails to improve. Record exact native stream replay and immutable preceding slots. No ordinary-language generation, question understanding, RecGen equivalence to an independent unrolled reference, or external performance claim follows from this test.

```sh
python experiments/kv_c_backbone_scale.py DATA --arm narrow --seed 11117 --held TEMP.pt --save narrow-11117.pt > narrow-11117.json
# Repeat with arm wide and seed 11141 under the same protocol.
```
