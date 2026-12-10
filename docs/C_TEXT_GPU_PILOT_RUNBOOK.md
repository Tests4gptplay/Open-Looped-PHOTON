# GPU pilot for the real text-only 0.6B target

The shared TextC graph and 604,438,528-parameter configuration have passed CPU byte-pilot training and meta tensor checks. An independent [full-size CPU pilot](C_TEXT_0P6B_CPU_PILOT_RESULTS.md) trained two checkpoints with Adafactor; it does not verify this AdamW GPU path. Run this GPU pilot only on an authorized GPU with a CUDA/ROCm-enabled PyTorch build. Measure actual VRAM and profile training before committing to a material job. A short successful GPU run is a training-feasibility test, not language-model convergence.

Use Python 3.12, accelerator-enabled PyTorch, and tokenizers 0.22.1. Download [the pinned Qwen tokenizer](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/tokenizer.json) as TOKENIZER.json. The trainer verifies SHA-256. The short book corpus below is only for pilot smoke, not the target training mixture.

```sh
python experiments/train_c_text.py --meta --config configs/c_text_0p6b_geometry.json
python experiments/train_c_text.py --config configs/c_text_0p6b_geometry.json --tokenizer TOKENIZER.json --train DATA/11.txt DATA/174.txt --held DATA/98.txt DATA/74.txt --device cuda --bf16 --batch 1 --context 64 --seed 14017 --steps 20 --save-every 10 --refinements 0 --save c0.pt
# Repeat with --refinements 2 --save c2.pt; test process restart with a 10-step run, then --resume c2.pt to step 20.
python experiments/eval_c_text_token_checkpoints.py --device cuda --bf16 --tokenizer TOKENIZER.json --no-loop c0.pt --loop c2.pt --held DATA/98.txt DATA/74.txt --context 64 --rows 12 --decode 8
```

The token evaluator checks saved text data/tokenizer identifiers before comparing held token NLL, native generation and cache/timing. It is exercised with CPU checkpoints, not an actual 0.6B GPU run. Later matched-token and matched-compute comparisons should follow the [external comparison contract](C_TEXT_0P6B_AND_LOOP_COMPARISON.md).
