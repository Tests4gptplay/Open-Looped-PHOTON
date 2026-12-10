"""Pinned research baseline for explicit-key retrieval, separate from generate.py."""
import argparse
import json
from pathlib import Path

import torch

from kv_bc_matched_reader import Reader, VOCAB, backbone, digest, encode, features, observed_key

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "checkpoints/marked-retrieval-baseline.json"
QUERY_KEYS = "2468"


class MarkedRetriever:
    def __init__(self, arm=None):
        self.baseline = json.loads(MANIFEST.read_text(encoding="utf-8"))
        if self.baseline["schema"] != "marked-retrieval-baseline-v1":
            raise ValueError("unsupported marked retrieval baseline")
        self.arm = self.baseline["default_arm"] if arm is None else arm
        if self.arm not in ("B", "C"):
            raise ValueError("expected retrieval arm B or C")
        spec = self.baseline["arms"][self.arm]
        seed = self.baseline["seed"]
        self.writer, writer_sha = backbone(self.arm, seed)
        if writer_sha != spec["writer_sha256"] or self.writer.depth != self.baseline["loop_depth"]:
            raise ValueError("retrieval writer does not match the pinned baseline")
        self.reader = Reader(2 * self.writer.core.d2).eval().requires_grad_(False)
        path = ROOT / spec["reader"]
        if digest(path.read_bytes()) != spec["reader_sha256"]:
            raise ValueError("retrieval reader does not match the pinned checksum")
        stored = torch.load(path, map_location="cpu", weights_only=True)
        expected = (self.arm, seed, writer_sha, self.baseline["reader_updates"])
        identity = (stored["arm"], stored["seed"], stored["parent_sha"], stored["steps"])
        if identity != expected:
            raise ValueError("retrieval reader metadata does not match its writer")
        self.reader.load_state_dict(stored["reader"], strict=True)

    @torch.no_grad()
    def predict(self, prompts):
        if not prompts:
            raise ValueError("provide at least one marked prompt")
        width = len(prompts[0])
        if any(len(p) != width for p in prompts):
            raise ValueError("batch prompts must have the same character count")
        group = self.writer.group
        if width < 2*group or width % group:
            raise ValueError(f"prompt length must be a multiple of {group}, with at least two groups")
        for p in prompts:
            if p[-4:-2] != " ?" or p[-2] not in QUERY_KEYS or p[-1] != "?":
                raise ValueError("prompt must end in a visible query: space, question mark, key (2/4/6/8), question mark")
            if any(c not in VOCAB for c in p):
                raise ValueError("prompt contains a character outside the model vocabulary")
        frame = encode(prompts)
        cache = features(self.writer, frame)
        index, values = self.reader(cache, observed_key(frame))
        null = cache.size(1) - 1
        return [
            dict(arm=self.arm, seed=self.baseline["seed"], reader_updates=self.baseline["reader_updates"],
                 context_chars=width, evaluated_context=width in self.baseline["evaluated_context_chars"],
                 pair_start=None if i == null else i,
                 generated="".join(VOCAB[j] for j in tokens))
            for i, tokens in zip(index.tolist(), values.tolist(), strict=True)
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True, type=Path, help="file with one marked prompt")
    parser.add_argument("--arm", choices=("B", "C"), help="override the research baseline (normally C)")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    # A file may have a final line ending. Do not strip spaces or pad/normalize its prompt.
    try:
        text = args.prompt.read_text(encoding="utf-8").removesuffix("\n")
        result, = MarkedRetriever(args.arm).predict([text])
    except (OSError, ValueError) as e:
        parser.exit(2, f"{e}\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
