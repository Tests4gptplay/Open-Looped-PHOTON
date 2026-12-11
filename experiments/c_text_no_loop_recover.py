"""Rebuild the no-Loop CPU baseline from public inputs; never uploads weights."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MANIFESTS = {
    1024: "08d271485bb7bd93068627029e643364524ff732e55710dbbc4b45961eaf3596",
    6144: "25486b023c9c3d2adeaeadd9c2973ff258031a2b6b3b51454b339c00b1db3b64",
}
RESULTS = REPO / "results/c-text-corpus-scale"
BASE = REPO / "results/c-text-cpu-scale-pilot/r0.json"
CONFIG = REPO / "configs/c_text_0p6b_geometry.json"
TOKENIZER = ("https://huggingface.co/Qwen/Qwen3-0.6B/resolve/"
             "c1899de289a04d12100db370d81485cdf75e47ca/tokenizer.json")
QWEN = "qwen3-0p6b-base-64-windows.json"
EVAL_STEPS = {1024, 1536, 2048, 3072, 4096, 6144}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    pending = path.with_suffix(path.suffix+".tmp")
    pending.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")
    pending.replace(path)


def execute(experiment, *args):
    subprocess.run([sys.executable, "-u", str(REPO/"experiments"/experiment),
                    *map(str, args)], cwd=REPO, check=True)


def sources():
    m = read(RESULTS/"manifest.json")
    books = {str(n): b["sha256"] for n, b in m["books"].items()}
    for n, digest in (*read(BASE)["train"], *read(BASE)["held"]):
        n = Path(n).stem
        if books.get(n, digest) != digest:
            raise ValueError(f"conflicting source digests for {n}")
        books[n] = digest
    return books, m["tokenizer_sha256"]


def book_urls(n):
    if not n.isdecimal():
        raise ValueError("non-numeric Gutenberg book ID")
    return [f"https://www.gutenberg.org/cache/epub/{n}/pg{n}.txt",
            f"https://www.gutenberg.org/ebooks/{n}.txt.utf-8",
            f"https://www.gutenberg.org/files/{n}/{n}-0.txt"]


def prepare_data(w, fetch):
    actual = w / "data"
    actual.mkdir(exist_ok=True)
    books, tok = sources()
    inputs = [(actual/f"{n}.txt", h, book_urls(n)) for n, h in books.items()]
    inputs.append((actual/"tokenizer.json", tok, [TOKENIZER]))

    def check(entry):
        p, expected, urls = entry
        if p.is_file() and sha(p) == expected:
            return
        if not fetch:
            raise ValueError(f"missing or changed source {p.name}")
        temp = p.with_suffix(".download")
        for u in urls:
            got = subprocess.run(["curl", "-fLsS", "--retry", "1", "--connect-timeout",
                                  "8", "--max-time", "90", "-o", str(temp), u])
            if got.returncode:
                continue
            raw = temp.read_bytes()
            lf = raw.replace(b"\r\n", b"\n")
            candidates = (raw, lf, lf.replace(b"\n", b"\r\n")) if p.suffix == ".txt" else (raw,)
            for data in candidates:
                if hashlib.sha256(data).hexdigest() == expected:
                    temp.write_bytes(data)
                    temp.replace(p)
                    return
        raise ValueError(f"could not recover frozen bytes for {p.name}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(check, inputs))
    print(f"verified {len(inputs)} source digests", flush=True)


def manifest(w, n):
    return w/f"manifest-{n}.json"


def checked_manifest(w, n):
    path = manifest(w, n)
    if not path.is_file() or sha(path) != MANIFESTS[n]:
        raise ValueError(f"manifest {n} does not match the published digest")
    return path


def setup(w):
    prepare_data(w, True)
    for n in MANIFESTS:
        path = manifest(w, n)
        if not path.exists():
            execute("c_text_corpus_scale.py", "freeze", "--data", w/"data",
                    "--manifest", path, "--config", CONFIG, "--steps", n)
        checked_manifest(w, n)


def pilot(w):
    p = w/"r0-pilot.pt"
    report = w/"r0-pilot.json"
    if not p.exists():
        execute("c_text_cpu_scale_pilot.py", "--config", CONFIG, "--tokenizer",
                w/"data/tokenizer.json", "--train", w/"data/11.txt", w/"data/174.txt",
                "--held", w/"data/98.txt", w/"data/74.txt", "--refinements", 0,
                "--steps", 20, "--checkpoint", p, "--out", report)
    original, actual = read(BASE), read(report)
    for k in ("held_initial", "held_final", "parameters", "refinements", "seed", "lr", "optimizer"):
        if actual[k] != original[k]:
            raise ValueError(f"pilot mismatch: {k}")
    keys = ("input_sha256", "loss", "grad_norm")
    if [[r[k] for k in keys] for r in actual["trace"]] != [
            [r[k] for k in keys] for r in original["trace"]]:
        raise ValueError("pilot step trace differs from the published reference")
    return p, write_pilot_seal(w, p)


def write_pilot_seal(w, p):
    import torch
    d = torch.load(p, weights_only=True, mmap=True, map_location="cpu")
    # Checkpoint stores numeric held-book keys; JSON represents them as strings.
    embedded = json.loads(json.dumps(d["report"]))
    report = read(w/"r0-pilot.json")
    # This one measurement is collected after the checkpoint is written.
    report.pop("peak_rss_kib_after_optional_save", None)
    if d["step"] != 20 or embedded != report:
        raise ValueError("pilot report and checkpoint disagree")
    seal = w/"pilot-replay-verified.json"
    write(seal, dict(step=20, checkpoint_sha256=sha(p), trace_exact=True, held_exact=True))
    return seal


def inspect(w):
    import torch
    p = w/"r0-latest.pt"
    digest = sha(p)
    for name in ("r0-latest.pt.json", "r0-latest.pt.prepared.json"):
        seal = w/name
        if seal.is_file():
            s = read(seal)
            if (s["size"], s["sha256"]) == (p.stat().st_size, digest):
                break
    else:
        raise ValueError("no matching checkpoint seal; preserve the suspect files and use a new workspace")
    d = torch.load(p, weights_only=True, mmap=True, map_location="cpu")
    result = d["result"]
    cursor = s["cursor"]
    if d["step"] != 20+cursor or len(result["trace"]) != cursor:
        raise ValueError("checkpoint/trace cursor mismatch")
    if {int(v["step"].item()) for v in d["optimizer"]["state"].values()} != {d["step"]}:
        raise ValueError("optimizer cursor mismatch")
    if result["parameters"] != 604438528 or result["refinements"] != 0:
        raise ValueError("wrong checkpoint architecture")
    last = max(map(int, result["evaluations"]))
    value = result["evaluations"][str(last)]
    publish = RESULTS/f"qwen3-0p6b-base-vs-r0-update{last}.json"
    matched = None
    if publish.exists():
        old = read(publish)
        matched = {b: r["mean_nll"] for b, r in value["by_book"].items()} == {
            b: r["student_nll"] for b, r in old["by_book"].items()}
        if not matched and not any(t["after_update"] < last for t in result.get("cpu_thread_transitions", [])):
            raise ValueError("the checkpoint does not reproduce the published held-book means")
    return dict(**s, eval_update=last, held_nll=statistics.mean(
        b["mean_nll"] for b in value["by_book"].values()),
        matches_published_means=matched)


def compare(w, step, n, report):
    dst = w/f"qwen-base-vs-r0-{step}.json"
    options = ["--reference-manifest", checked_manifest(w, 1024)] if n != 1024 else []
    execute("c_text_qwen_base_reference.py", "compare", "--reference", RESULTS/QWEN,
            "--student", report, "--manifest", checked_manifest(w, n),
            "--update", step, "--out", dst, *options)
    val = read(dst)
    return val["ppl_ratio"] <= 1.10 and sum(
        a["ppl_ratio"] <= 1.15 for a in val["by_book"].values()) >= 3


def train(w, target, threads, allow_thread_transition):
    import torch
    if str(torch.__version__) != "2.10.0+cpu":
        raise ValueError("use the pinned CPU torch version")
    setup(w)
    p = w/"r0-latest.pt"
    cursor = inspect(w)["cursor"] if p.exists() else 0
    if cursor > target:
        raise ValueError("requested target precedes the existing checkpoint")
    if cursor == 0:
        initial, seal = pilot(w)
    for step in range(cursor+16, target+1, 16):
        n = 1024 if step <= 1024 else 6144
        report = w/("r0-replayed.json" if n == 1024 else "r0-extended.json")
        if cursor == 0:
            flags = ["--pilot", initial, "--pilot-verification", seal]
        else:
            flags = ["--resume", p]
            if cursor == 1024:
                # A restart at the exact expansion boundary must not skip the monitor gate.
                first = w/"r0-replayed.json"
                ck = torch.load(p, weights_only=True, mmap=True, map_location="cpu")
                write(first, ck["result"])
                del ck
                if compare(w, 1024, 1024, first):
                    print("Monitor gate passed; independent holdout is next. Loop not started.")
                    return
                flags += ["--previous-manifest", checked_manifest(w, 1024)]
        execute("c_text_corpus_replay_resume.py", "--data", w/"data", "--manifest",
                checked_manifest(w, n), "--until", step, "--save", p, "--out", report, "--threads", threads,
                *(["--allow-thread-transition"] if allow_thread_transition else []), *flags)
        cursor = step
        if step in EVAL_STEPS:
            print(json.dumps(inspect(w)), flush=True)
            if compare(w, step, n, report):
                print("Monitor gate passed; independent holdout is next. Loop not started.")
                return


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "verify", "train"))
    p.add_argument("--workdir", type=Path, required=True)
    p.add_argument("--until", type=int, default=2048)
    p.add_argument("--threads", type=int, choices=(6, 8), default=8)
    p.add_argument("--allow-thread-transition", action="store_true")
    a = p.parse_args()
    if a.until % 16 or not 16 <= a.until <= 6144:
        p.error("--until must be a multiple of 16 between 16 and 6144")
    w = a.workdir.resolve()
    w.mkdir(parents=True, exist_ok=True)
    os.environ.update(OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads), MALLOC_ARENA_MAX="2",
                      TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")
    if a.mode == "verify":
        prepare_data(w, False)
        for n in MANIFESTS:
            checked_manifest(w, n)
        print(json.dumps(inspect(w)), flush=True)
        return
    with (w/"replay-engine.lock").open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if a.mode == "prepare":
            setup(w)
        else:
            train(w, a.until, a.threads, a.allow_thread_transition)


if __name__ == "__main__":
    main()
