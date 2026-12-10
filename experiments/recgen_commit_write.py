"""Explicit experimental accept-time writer; native generation remains default."""
import torch

from open_looped_photon_kv_repair import AcceptedWrite


class CommitWriteBridge(AcceptedWrite):
    def __init__(self, *, policy, **config):
        super().__init__(**config)
        if policy not in ("native", "blend", "tail", "blend-tail"):
            raise ValueError(f"unknown RecGen write policy {policy!r}")
        self.policy=policy
        self.write=policy!="native"
        self.reencode=policy in ("blend","blend-tail")
        self.tail_scale=2. if policy in ("tail","blend-tail") else 0.

    def prefill(self,prompt):
        # The opt-in must also work for groups accepted in the initial prompt.
        # Historical bulk-prefill bypasses the observed-write transaction.
        if prompt.ndim!=2 or prompt.dtype!=torch.long:
            raise ValueError("prompt is a batch of token IDs")
        s=super().prefill(prompt[:,:0])
        for j in range(prompt.size(1)):
            s=self.accept(s,self.predict(s),prompt[:,j:j+1])
        return s
