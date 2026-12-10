"""Measure physical CPU training continuation of the Text C 0.6B step-20 arms."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import statistics
import time

import torch
from torch.nn import functional as F

from train_c_text import TextC, codec, dataset, held


def report_write(path, data):
    tmp = path.with_suffix(".json.partial")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with a.checkpoint.open("rb") as f:
        ck_sha = hashlib.file_digest(f, "sha256").hexdigest()
    assert ck_sha == a.checkpoint_sha, "unexpected input checkpoint bytes"
    ck = torch.load(a.checkpoint, weights_only=True, mmap=True, map_location="cpu")
    conf, base = ck["config"], ck["report"]
    assert ck["step"] == 20 and base["context"] == 32
    assert base["refinements"] in (0, 2) and base["optimizer"] == "torch.optim.Adafactor"
    with torch.device("meta"):
        model = TextC(conf)
    model.load_state_dict(ck["model"], strict=True, assign=True)
    assert sum(p.numel() for p in model.parameters()) == 604_438_528
    opt = torch.optim.Adafactor(model.parameters(), lr=base["lr"], foreach=False)
    opt.load_state_dict(ck["optimizer"])
    rng = torch.Generator()
    rng.set_state(ck["sampling_rng"])
    torch.set_rng_state(ck["torch_rng"])
    encode, tokenizer_sha = codec(conf, a.tokenizer)
    train, train_sha = dataset(a.train, encode)
    valid, valid_sha = dataset(a.held, encode)
    assert (tokenizer_sha, train_sha, valid_sha) == (
        base["tokenizer_sha256"], base["train"], base["held"])
    assert min(map(len, train + valid)) > a.context
    refinement = base["refinements"]
    result = dict(
        format="text-c-cpu-context-extension-v1", run_status="in_progress",
        parameters=604_438_528, base_sha256=ck_sha, base_step=ck["step"],
        context=a.context, batch=a.batch, refinements=refinement,
        threads=a.threads, torch_version=str(torch.__version__),
        train=train_sha, held=valid_sha, tokenizer_sha256=tokenizer_sha,
        optimizer="torch.optim.Adafactor", lr=base["lr"], dtype="float32",
        eval_windows_per_book=a.eval_windows, trace=[],
        target_updates=a.steps, output_checkpoint=False,
    )
    result["held_initial"] = held(model, valid, a.context, refinement, "cpu", count=a.eval_windows)
    model.train()
    for step in range(ck["step"] + 1, ck["step"] + a.steps + 1):
        book_ids = [(step - 1 + i) % len(train) for i in range(a.batch)]
        starts = [int(torch.randint(len(train[b])-a.context+1, (1,), generator=rng)) for b in book_ids]
        x = torch.stack([train[b][pos:pos+a.context] for b, pos in zip(book_ids, starts, strict=True)])
        opt.zero_grad(set_to_none=True)
        start = time.perf_counter()
        logits = model(x, refinements=refinement)
        loss = F.cross_entropy(logits[:, 1:].flatten(0, 1), x[:, 1:].flatten())
        fw = time.perf_counter()
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        bw = time.perf_counter()
        opt.step()
        done = time.perf_counter()
        value = float(loss.detach())
        if not torch.isfinite(loss.detach()):
            raise RuntimeError("nonfinite training loss")
        row = dict(step=step, books=book_ids, starts=starts, loss=value,
                   grad_norm=float(grad), step_s=done-start, forward_s=fw-start,
                   backward_and_clip_s=bw-fw, optimizer_s=done-bw,
                   input_sha256=hashlib.sha256(x.numpy().tobytes()).hexdigest(),
                   peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        result["trace"].append(row)
        report_write(a.out, result)
        print(json.dumps(row, allow_nan=False), flush=True)
        del logits, loss
    opt.zero_grad(set_to_none=True)
    tokens_per_step = (a.context - 1) * a.batch
    times = [row["step_s"] for row in result["trace"][1:]]
    med = statistics.median(times)
    result.update(
        held_final=held(model, valid, a.context, refinement, "cpu", count=a.eval_windows),
        median_step_s_excluding_first=med, supervised_tokens=tokens_per_step*a.steps,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        median_tokens_per_second_excluding_first=tokens_per_step/med, run_status="complete",
    )
    report_write(a.out, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint", "tokenizer", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--checkpoint-sha", required=True)
    for k in ("train", "held"):
        p.add_argument("--" + k, type=Path, nargs=2, required=True)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--context", type=int, required=True)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--eval-windows", type=int, default=8)
    a = p.parse_args()
    if a.steps < 2 or not 8 <= a.context <= 256 or not 1 <= a.batch <= 2 or min(a.threads, a.eval_windows) < 1:
        p.error("expected at least two steps, context 8..256, batch 1..2, positive threads/eval windows")
    if a.context * a.batch > 256:
        p.error("CPU pilot limits batch multiplied by context to at most 256")
    run(a)
