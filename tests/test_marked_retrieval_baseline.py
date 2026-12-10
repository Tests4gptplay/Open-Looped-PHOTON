"""Integration coverage for the documented default and explicit B override."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


class BaselineCLI(unittest.TestCase):
    def run_cli(self, filename, arm=None):
        cmd = [sys.executable, "experiments/retrieve_marked.py", "--prompt", filename]
        if arm:
            cmd += ["--arm", arm]
        return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)

    def test_default_c_recovers_value(self):
        out = self.run_cli("examples/marked-retrieval.txt")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(json.loads(out.stdout), {
            "arm": "C", "seed": 8441, "reader_updates": 3300, "context_chars": 40,
            "evaluated_context": True, "pair_start": 1, "generated": "aeo.",
        })

    def test_default_c_missing_key(self):
        out = self.run_cli("examples/marked-retrieval-missing.txt")
        self.assertEqual(out.returncode, 0, out.stderr)
        got = json.loads(out.stdout)
        self.assertEqual(got["arm"], "C")
        self.assertIsNone(got["pair_start"])
        self.assertTrue(got["generated"].startswith("."))

    def test_explicit_b_uses_comparison_checkpoint(self):
        out = self.run_cli("examples/marked-retrieval.txt", "B")
        self.assertEqual(out.returncode, 0, out.stderr)
        got = json.loads(out.stdout)
        self.assertEqual(got["arm"], "B")
        self.assertEqual(got["reader_updates"], 3300)

    def test_missing_file_errors(self):
        out = self.run_cli("examples/nonexistent-marked-retrieval.txt")
        self.assertEqual(out.returncode, 2)
        self.assertEqual(out.stdout, "")
