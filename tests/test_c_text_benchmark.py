"""Focused contract for the native byte-model benchmark."""
import sys
from pathlib import Path
import unittest

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from c_text_llm import TextC
from c_text_llm_benchmark import generation_metrics, memory_cases, sequence_metrics, timing_metrics, windows


class NativeBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(847)
        cls.model=TextC(dict(hidden_size=16,intermediate_size=32,head_dim=8,attention_heads=2,kv_heads=1,
            vocab_size=257,chunk_factors=[2,2],layer_stages={k:1 for k in ('enc1','enc2','dec2','dec1')})).eval()
        cls.device=torch.device('cpu')
        cls.book=(b'The quick brown fox jumps over the old log.\n'*100)

    def test_disjoint_windows_are_reproducible(self):
        offsets=windows(self.book,8,37,987)
        self.assertEqual(offsets,windows(self.book,8,37,987))
        starts=sorted(i for i,_ in offsets)
        self.assertTrue(all(b-a>=37 for a,b in zip(starts,starts[1:])))

    def test_perturbation_changes_only_source_name(self):
        for _,a,b,y,z in memory_cases(self.book,4,20):
            self.assertEqual(len(a),len(b))
            self.assertIn(y,a)
            self.assertIn(z,b)
            self.assertEqual(a[:a.index(y)], b[:b.index(z)])
            self.assertEqual(a[a.index(y)+len(y):], b[b.index(z)+len(z):])

    def test_same_position_scoring_and_native_parity(self):
        s=sequence_metrics(self.model,self.book,2,self.device,2,12,612)
        self.assertEqual(s['target_bytes'],24)
        self.assertGreater(s['bits_per_byte'],0)
        gen=generation_metrics(self.model,self.book,2,self.device,2,7,8,123)
        self.assertLess(gen['max_parallel_vs_native_logit_delta'],5e-5)
        self.assertEqual(gen['parallel_vs_native_argmax_differences'],0)

    def test_cache_occupancy_uses_actual_commits(self):
        r=timing_metrics(self.model,self.book,0,self.device,[7],5,1)[7]
        self.assertEqual(r['cache_after_prefill']['committed_groups'],1)
        self.assertEqual(r['cache_after_decode']['committed_groups'],3)
        self.assertEqual(r['cache_after_decode']['kv_bytes'],3*r['cache_after_prefill']['kv_bytes'])
        self.assertGreater(r['median_steady_tokens_per_s'],0)
