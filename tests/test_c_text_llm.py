import json
from pathlib import Path
import sys
import unittest

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments'))
from c_text_llm import TextC


class TextContracts(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(514)
        self.c=json.loads((ROOT/'configs/c_text_cpu_pilot.json').read_text())
        self.m=TextC(self.c).eval()
        self.x=torch.randint(256,(2,21))

    @torch.no_grad()
    def test_batch_stream_parity_and_no_future(self):
        for loops in (0,1,2):
            full=self.m(self.x,refinements=loops)
            for t in range(21):
                state=self.m.prefill(self.x[:,:t])
                next=self.m.predict(state,refinements=loops)
                torch.testing.assert_close(full[:,t],next,atol=6e-6,rtol=0.)
            for t in (0,1,2,3,4,9,13):
                alt=self.x.clone();alt[:,t:]=(alt[:,t:]+1)%256
                torch.testing.assert_close(full[:,:t+1],self.m(alt,refinements=loops)[:,:t+1],atol=0.,rtol=0.)

    @torch.no_grad()
    def test_loop_changes_predictions_without_writing_and_commit_is_append_only(self):
        s=self.m.prefill(self.x[:,:7])
        old=tuple(tuple(x.clone() for x in p) for p in s.caches)
        self.assertGreater((self.m.predict(s,0)-self.m.predict(s,2)).abs().max().item(),1e-4)
        full=self.m.accept(s,self.x[:,7:8])
        other=self.m.accept(s,(self.x[:,7:8]+1)%256)
        self.assertEqual(full.committed_groups,s.committed_groups+1)
        for a,p in zip(old,s.caches,strict=True):
            self.assertTrue(all(torch.equal(i,j) for i,j in zip(a,p,strict=True)))
        for p,a in zip(s.caches,full.caches,strict=True):
            self.assertTrue(all(torch.equal(i,j[:,:,:-1]) for i,j in zip(p,a,strict=True)))
        self.assertFalse(torch.equal(full.caches[0][0][:,:,-1],other.caches[0][0][:,:,-1]))
        replay=self.m.prefill(self.x[:,:8])
        torch.testing.assert_close(replay.top,full.top,atol=6e-6,rtol=0.)

    def test_0p6b_unique_parameters_meta(self):
        c=json.loads((ROOT/'configs/c_text_0p6b_geometry.json').read_text())
        with torch.device('meta'):
            m=TextC(c)
        self.assertEqual(sum(p.numel() for p in m.parameters()),604438528)


if __name__=='__main__':
    unittest.main()
