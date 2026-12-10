"""P0.3.1 PHOTON-aligned two-level hierarchy + Chain Loop prototype.

This is a small PyTorch structure probe, not a trained language model.
Run: python looped_photon_hierarchy_chain_v04.py
"""
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ChainState:
    """Loop-owned state; distinct from PHOTON encoder/decoder representations."""
    fine_feedback: torch.Tensor
    coarse_feedback: torch.Tensor
    round_index: int = 0


@dataclass
class RecGenState:
    """Toy streaming state; top-level inputs are retained as a cache surrogate."""
    top_level_inputs: torch.Tensor
    top_level_states: torch.Tensor
    update_count: int = 0


class ContextChunker(nn.Module):
    """PHOTON-style chunk concatenation followed by a learned projection."""
    def __init__(self, chunk_size: int, in_dim: int, out_dim: int):
        super().__init__()
        self.chunk_size = chunk_size
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.proj = nn.Linear(chunk_size * in_dim, out_dim)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        # [B, N*C, Din] -> [B, N, C*Din] -> [B, N, Dout]
        b, length, width = states.shape
        if width != self.in_dim or length % self.chunk_size:
            raise ValueError("input shape does not align with chunker")
        grouped = states.reshape(b, length // self.chunk_size, self.chunk_size, width)
        return self.proj(grouped.reshape(b, grouped.shape[1], self.chunk_size * width))

    def grouped(self, states: torch.Tensor) -> torch.Tensor:
        b, length, width = states.shape
        if width != self.in_dim or length % self.chunk_size:
            raise ValueError("input shape does not align with chunker")
        return states.reshape(b, length // self.chunk_size, self.chunk_size, width)


class CausalContextEncoder(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.block = nn.TransformerEncoderLayer(
            d_model=width, nhead=heads, dim_feedforward=width * 2,
            dropout=0.0, batch_first=True, norm_first=True,
        )
        self.norm = nn.LayerNorm(width)

    @staticmethod
    def causal_mask(length: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.ones(length, length, dtype=torch.bool, device=device), diagonal=1)

    def forward(self, summaries: torch.Tensor) -> torch.Tensor:
        mask = self.causal_mask(summaries.shape[1], summaries.device)
        return self.norm(summaries + self.block(summaries, src_mask=mask))


class ContextConverter(nn.Module):
    """Map one parent latent into a short learned conditioning prefix."""
    def __init__(self, in_dim: int, out_dim: int, prefix_len: int, rank: int = 12):
        super().__init__()
        self.out_dim = out_dim
        self.prefix_len = prefix_len
        self.down = nn.Linear(in_dim, rank, bias=False)
        self.up = nn.Linear(rank, prefix_len * out_dim, bias=False)
        self.direct = nn.Linear(in_dim, out_dim, bias=False)
        self.gate = nn.Parameter(torch.ones(prefix_len, out_dim))
        self.bias = nn.Parameter(torch.zeros(prefix_len, out_dim))

    def forward(self, parent: torch.Tensor) -> torch.Tensor:
        b, n, _ = parent.shape
        correction = self.up(F.silu(self.down(parent))).reshape(b, n, self.prefix_len, self.out_dim)
        direct = self.direct(parent).unsqueeze(2)
        return direct * self.gate[None, None, :, :] + correction + self.bias[None, None, :, :]


class ChunkLocalCausalDecoder(nn.Module):
    """Parallel teacher-forced path; each position sees prefix + shifted targets.

    The shift means output position j consumes only the target states < j from
    its own chunk. This implements the paper's training-time causal alignment.
    """
    def __init__(self, width: int, heads: int, prefix_len: int):
        super().__init__()
        self.prefix_len = prefix_len
        self.block = nn.TransformerEncoderLayer(
            d_model=width, nhead=heads, dim_feedforward=width * 2,
            dropout=0.0, batch_first=True, norm_first=True,
        )
        self.norm = nn.LayerNorm(width)

    @staticmethod
    def causal_mask(length: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.ones(length, length, dtype=torch.bool, device=device), diagonal=1)

    def forward(self, prefix: torch.Tensor, teacher_states: torch.Tensor) -> torch.Tensor:
        # prefix: [B,N,R,D], teacher_states: [B,N,C,D]
        b, n, r, width = prefix.shape
        if r != self.prefix_len or teacher_states.shape[:2] != (b, n) or teacher_states.shape[-1] != width:
            raise ValueError("decoder prefix/teacher shape mismatch")
        c = teacher_states.shape[2]
        shifted = torch.cat([torch.zeros_like(teacher_states[:, :, :1]), teacher_states[:, :, :-1]], dim=2)
        sequence = torch.cat([prefix, shifted], dim=2).reshape(b * n, r + c, width)
        mask = self.causal_mask(r + c, sequence.device)
        decoded = self.norm(sequence[:, r:, :] + self.block(sequence, src_mask=mask)[:, r:, :])
        return decoded.reshape(b, n, c, width).reshape(b, n * c, width)


class LoopedPhotonHierarchyPrototype(nn.Module):
    def __init__(self, d0=12, d1=16, d2=16, chunk1=2, chunk2=2, vocab=23,
                 prefix1=2, prefix2=2):
        super().__init__()
        self.d0, self.d1, self.d2 = d0, d1, d2
        self.chunk1, self.chunk2 = chunk1, chunk2
        self.vocab = vocab

        # Bottom-up hierarchy: C1 -> F1 -> C2 -> F2.
        self.chunker1 = ContextChunker(chunk1, d0, d1)
        self.fine_encoder = CausalContextEncoder(d1, heads=4)
        self.chunker2 = ContextChunker(chunk2, d1, d2)
        self.coarse_encoder = CausalContextEncoder(d2, heads=4)

        # Top-down hierarchy: U2 -> G2 -> U1 -> G1.
        self.converter2 = ContextConverter(d2, d1, prefix2)
        self.decoder2 = ChunkLocalCausalDecoder(d1, heads=4, prefix_len=prefix2)
        self.converter1 = ContextConverter(d1, d0, prefix1)
        self.decoder1 = ChunkLocalCausalDecoder(d0, heads=3, prefix_len=prefix1)
        self.start_coarse = nn.Parameter(torch.zeros(1, 1, d2))
        self.start_fine = nn.Parameter(torch.zeros(1, 1, d1))

        # Multi-scale mismatch -> next ChainState.
        self.fine_feedback_proj = nn.Linear(d1, d1)
        self.coarse_feedback_proj = nn.Linear(d2, d2)
        self.fine_feedback_gate = nn.Parameter(torch.tensor(0.1))
        self.coarse_feedback_gate = nn.Parameter(torch.tensor(0.1))
        self.lm_head = nn.Linear(d0, vocab)

    @staticmethod
    def shift_right(x: torch.Tensor) -> torch.Tensor:
        return torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], dim=1)

    def initial_chain_state(self, x0: torch.Tensor) -> ChainState:
        b, length, _ = x0.shape
        if length % (self.chunk1 * self.chunk2):
            raise ValueError("length must align to both hierarchy levels")
        n_fine = length // self.chunk1
        n_coarse = n_fine // self.chunk2
        return ChainState(
            fine_feedback=x0.new_zeros(b, n_fine, self.d1),
            coarse_feedback=x0.new_zeros(b, n_coarse, self.d2),
            round_index=0,
        )

    def hierarchy_step(self, x0: torch.Tensor, state: ChainState) -> Tuple[ChainState, Dict[str, torch.Tensor]]:
        # Fixed external input X0; the Loop only changes internal feedback state.
        a1_base = self.chunker1(x0)
        a1 = a1_base + self.shift_right(state.fine_feedback)
        x1 = self.fine_encoder(a1)

        a2_base = self.chunker2(x1)
        a2 = a2_base + self.shift_right(state.coarse_feedback)
        x2 = self.coarse_encoder(a2)

        # D2 reconstructs fine-level states from previous coarse latents.
        coarse_parent = torch.cat([self.start_coarse.expand(x0.shape[0], 1, -1), x2[:, :-1]], dim=1)
        u2 = self.converter2(coarse_parent)
        xhat1 = self.decoder2(u2, self.chunker2.grouped(x1)).reshape(x1.shape)

        # D1 reconstructs token-level states from previous reconstructed fine latents.
        fine_parent = torch.cat([self.start_fine.expand(x0.shape[0], 1, -1), xhat1[:, :-1]], dim=1)
        u1 = self.converter1(fine_parent)
        xhat0 = self.decoder1(u1, self.chunker1.grouped(x0)).reshape(x0.shape)

        # Position/level-aligned reconstruction differences.
        mismatch1 = x1 - xhat1
        mismatch0 = x0 - xhat0
        fine_delta = mismatch1 + self.chunker1(mismatch0)
        coarse_delta = self.chunker2(mismatch1)

        next_state = ChainState(
            fine_feedback=(
                state.fine_feedback + torch.tanh(self.fine_feedback_gate) * self.fine_feedback_proj(fine_delta)
            ),
            coarse_feedback=(
                state.coarse_feedback + torch.tanh(self.coarse_feedback_gate) * self.coarse_feedback_proj(coarse_delta)
            ),
            round_index=state.round_index + 1,
        )
        aux = {
            "fine_summaries": a1,
            "fine_states": x1,
            "coarse_summaries": a2,
            "coarse_states": x2,
            "fine_reconstruction": xhat1,
            "token_reconstruction": xhat0,
            "mismatch_fine": mismatch1,
            "mismatch_token": mismatch0,
            "fine_norm": next_state.fine_feedback.detach().norm(dim=-1).mean(),
            "coarse_norm": next_state.coarse_feedback.detach().norm(dim=-1).mean(),
        }
        return next_state, aux

    def forward(self, x0: torch.Tensor, chain_steps: int = 1, return_aux: bool = False):
        if chain_steps < 1:
            raise ValueError("chain_steps must be >= 1")
        state = self.initial_chain_state(x0)
        trace: List[Dict[str, float]] = []
        aux = None
        for _ in range(chain_steps):
            state, aux = self.hierarchy_step(x0, state)
            trace.append({
                "round": float(state.round_index),
                "fine_feedback_norm": float(aux["fine_norm"]),
                "coarse_feedback_norm": float(aux["coarse_norm"]),
            })
        logits = self.lm_head(aux["token_reconstruction"])
        if return_aux:
            aux = dict(aux)
            aux["chain_state"] = state
            aux["trace"] = trace
            aux["chain_steps"] = chain_steps
            return logits, aux
        return logits

    def prefill_recgen_state(self, aux: Dict[str, torch.Tensor]) -> RecGenState:
        # The final prompt hierarchy provides the existing top-level context prefix.
        return RecGenState(
            top_level_inputs=aux["coarse_summaries"],
            top_level_states=aux["coarse_states"],
            update_count=0,
        )

    def advance_recgen_meta_context(self, recgen_state: RecGenState,
                                    decoder_bottleneck: torch.Tensor) -> RecGenState:
        """Advance once per new meta-context via C2(reconstruction) then F2 STEP.

        The toy Transformer has no incremental KV API, so the state retains top-level
        inputs and recomputes the causal prefix to emulate the streaming STEP result.
        """
        if decoder_bottleneck.shape[1] % self.chunk2:
            raise ValueError("decoder bottleneck must contain complete fine-level groups")
        groups = decoder_bottleneck.reshape(
            decoder_bottleneck.shape[0], -1, self.chunk2, self.d1
        )
        current = recgen_state
        for g in range(groups.shape[1]):
            summary = self.chunker2(groups[:, g])
            # chunker2 expects [B, N*C2, D1]; this single group yields [B,1,D2].
            combined = torch.cat([current.top_level_inputs, summary], dim=1)
            states = self.coarse_encoder(combined)
            current = RecGenState(
                top_level_inputs=combined,
                top_level_states=states,
                update_count=current.update_count + 1,
            )
        return current


def check_grad(module: nn.Module, name: str) -> float:
    grads = [p.grad for p in module.parameters() if p.grad is not None]
    assert grads, f"{name}: no gradients"
    assert all(torch.isfinite(g).all() for g in grads), f"{name}: non-finite gradients"
    norm = sum(g.float().norm().item() for g in grads)
    assert norm > 0.0, f"{name}: zero gradient"
    return norm


def run():
    torch.manual_seed(20261210)
    torch.set_num_threads(1)
    model = LoopedPhotonHierarchyPrototype().eval()
    x = torch.randn(2, 12, 12)

    # Two-level hierarchy shape and finite-value checks, baseline and Chain Loop.
    with torch.no_grad():
        for steps in (1, 2, 3):
            logits, aux = model(x, chain_steps=steps, return_aux=True)
            assert logits.shape == (2, 12, 23)
            assert aux["fine_states"].shape == (2, 6, 16)
            assert aux["coarse_states"].shape == (2, 3, 16)
            assert aux["fine_reconstruction"].shape == (2, 6, 16)
            assert aux["token_reconstruction"].shape == (2, 12, 12)
            assert aux["chain_state"].round_index == steps
            assert all(torch.isfinite(t).all() for t in [logits, aux["fine_states"], aux["coarse_states"],
                                                          aux["fine_reconstruction"], aux["token_reconstruction"]])
            print(f"chain_steps={steps}: hierarchy shapes and finite values OK")
            print("  trace:", aux["trace"])

    # Causal perturbation tests at token, fine-chunk, and coarse-group boundaries.
    x1 = torch.randn(1, 12, 12)
    with torch.no_grad():
        base = model(x1, chain_steps=2)
        changed_current = x1.clone(); changed_current[:, 0] += torch.randn_like(changed_current[:, 0]) * 3
        changed_token = x1.clone(); changed_token[:, 1] += torch.randn_like(changed_token[:, 1]) * 3
        changed_fine = x1.clone(); changed_fine[:, 2:4] += torch.randn_like(changed_fine[:, 2:4]) * 3
        changed_coarse = x1.clone(); changed_coarse[:, 8:12] += torch.randn_like(changed_coarse[:, 8:12]) * 3
        diffs = {
            "current_token_to_same_position0": (base[:, :1] - model(changed_current, chain_steps=2)[:, :1]).abs().max().item(),
            "future_token_to_prefix0": (base[:, :1] - model(changed_token, chain_steps=2)[:, :1]).abs().max().item(),
            "future_fine_chunk_to_prefix2": (base[:, :2] - model(changed_fine, chain_steps=2)[:, :2]).abs().max().item(),
            "future_coarse_group_to_prefix8": (base[:, :8] - model(changed_coarse, chain_steps=2)[:, :8]).abs().max().item(),
        }
    assert all(v == 0.0 for v in diffs.values()), diffs
    print("causal perturbation max diffs:", diffs)

    # Gradient coverage through both encoder/decoder levels and feedback bridges.
    model.train()
    x_train = torch.randn(2, 12, 12)
    targets = torch.randint(0, 23, (2, 12))
    logits = model(x_train, chain_steps=2)
    loss = F.cross_entropy(logits.reshape(-1, 23), targets.reshape(-1))
    loss.backward()
    modules = [
        ("chunker1", model.chunker1), ("fine_encoder", model.fine_encoder),
        ("chunker2", model.chunker2), ("coarse_encoder", model.coarse_encoder),
        ("converter2", model.converter2), ("decoder2", model.decoder2),
        ("converter1", model.converter1), ("decoder1", model.decoder1),
        ("fine_feedback_proj", model.fine_feedback_proj),
        ("coarse_feedback_proj", model.coarse_feedback_proj), ("lm_head", model.lm_head),
    ]
    for name, module in modules:
        print(f"gradient {name}: {check_grad(module, name):.6f}")
    assert model.fine_feedback_gate.grad is not None and torch.isfinite(model.fine_feedback_gate.grad)
    assert model.coarse_feedback_gate.grad is not None and torch.isfinite(model.coarse_feedback_gate.grad)

    # RecGen: prefill cache surrogate, then exactly one C2 -> F2 update for one meta-context.
    model.eval()
    with torch.no_grad():
        _, aux = model(x, chain_steps=3, return_aux=True)
        recgen = model.prefill_recgen_state(aux)
        one_meta_context = aux["fine_reconstruction"][:, -model.chunk2:, :]
        calls = {"n": 0}
        hook = model.coarse_encoder.register_forward_hook(lambda *_: calls.__setitem__("n", calls["n"] + 1))
        recgen_next = model.advance_recgen_meta_context(recgen, one_meta_context)
        hook.remove()
    assert recgen_next.update_count == 1 and calls["n"] == 1
    assert recgen_next.top_level_inputs.shape == (2, 4, 16)
    print("RecGen update after 3 Chain iterations: one top-level C2 -> F2 STEP")

    # Small fixed synthetic optimization smoke test.
    torch.manual_seed(20261211)
    train_model = LoopedPhotonHierarchyPrototype()
    optimizer = torch.optim.AdamW(train_model.parameters(), lr=2e-3)
    batch_x = torch.randn(8, 12, 12)
    batch_y = torch.randint(0, 23, (8, 12))
    with torch.no_grad():
        initial = F.cross_entropy(train_model(batch_x, chain_steps=2).reshape(-1, 23), batch_y.reshape(-1)).item()
    for _ in range(40):
        optimizer.zero_grad(set_to_none=True)
        pred = train_model(batch_x, chain_steps=2)
        train_loss = F.cross_entropy(pred.reshape(-1, 23), batch_y.reshape(-1))
        train_loss.backward()
        optimizer.step()
    with torch.no_grad():
        final = F.cross_entropy(train_model(batch_x, chain_steps=2).reshape(-1, 23), batch_y.reshape(-1)).item()
    assert torch.isfinite(torch.tensor([initial, final])).all() and final < initial, (initial, final)
    print(f"synthetic optimization: loss {initial:.4f} -> {final:.4f} (40 steps)")
    print("RESULT: P0.3.1 PHOTON-aligned two-level Chain Loop prototype checks passed")


if __name__ == "__main__":
    run()
