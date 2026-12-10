"""Two-level free-running RecGen reference and real top-encoder KV STEP.

Reuses v0.4 weights. Chain runs in prefill only; this isolates and verifies
RecGen STEP before combining free-running internal refinement with it.
"""
from dataclasses import dataclass
import json
import platform

import torch
from torch import nn
from torch.nn import functional as F

from looped_photon_hierarchy_chain_v04 import LoopedPhotonHierarchyPrototype


@dataclass(frozen=True)
class KV:
    k: torch.Tensor
    v: torch.Tensor


@torch.no_grad()
def step(encoder, summary, cache=None):
    """One query. Same weights and pre-norm/double residual as v0.4 F2."""
    block = encoder.block
    attn = block.self_attn
    if summary.ndim != 3 or summary.size(1) != 1:
        raise ValueError("STEP requires exactly one summary")
    if encoder.training or not block.norm_first or not attn._qkv_same_embed_dim:
        raise ValueError("STEP supports the v0.4 eval-mode, pre-norm F2 only")
    b, _, width = summary.shape
    h = attn.num_heads
    q, k, v = F.linear(block.norm1(summary), attn.in_proj_weight, attn.in_proj_bias).chunk(3, dim=-1)
    def as_heads(x):
        return x.reshape(b, 1, h, width // h).transpose(1, 2)
    q, k, v = map(as_heads, (q, k, v))
    if cache is not None:
        k = torch.cat([cache.k, k], dim=2)
        v = torch.cat([cache.v, v], dim=2)
    # The last query may see every key that exists, and no future key.
    applied = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
    applied = applied.transpose(1, 2).reshape(b, 1, width)
    x = summary + attn.out_proj(applied)
    y = x + block.linear2(block.activation(block.linear1(block.norm2(x))))
    return encoder.norm(summary + y), KV(k, v)


def next_local(decoder, prefix, previous):
    # Add only a current slot. Its supplied target is ignored by v0.4 shift.
    slot = prefix.new_zeros(prefix.size(0), 1, 1, prefix.size(-1))
    supplied = torch.cat((previous.unsqueeze(1), slot), dim=2)
    return decoder(prefix, supplied)[:, -1:]


def decode_meta(model, embedding, last_top, last_fine):
    """No teacher targets: upper states autoregress; tokens feed embeddings."""
    prefix = model.converter2(last_top)
    fine = prefix.new_empty(prefix.size(0), 0, model.d1)
    for _ in range(model.chunk2):
        fine = torch.cat([fine, next_local(model.decoder2, prefix, fine)], dim=1)
    logits = []
    inputs = []
    for i in range(model.chunk2):
        condition = model.converter1(last_fine if i == 0 else fine[:, i-1:i])
        past = condition.new_empty(prefix.size(0), 0, model.d0)
        for _ in range(model.chunk1):
            scores = model.lm_head(next_local(model.decoder1, condition, past))
            token = scores.argmax(-1)
            logits.append(scores)
            inputs.append(token)
            past = torch.cat([past, embedding(token)], dim=1)
    return torch.cat(inputs, dim=1), torch.cat(logits, dim=1), fine


@torch.no_grad()
def test(seed):
    torch.manual_seed(seed)
    model = LoopedPhotonHierarchyPrototype().eval()
    embedding = nn.Embedding(model.vocab, model.d0).eval()
    prompt = torch.randint(model.vocab, (2, 12))
    _, aux = model(embedding(prompt), 3, True)
    prefix = aux["coarse_summaries"]
    initial_top = aux["coarse_states"][:, -1:]
    initial_fine = aux["fine_reconstruction"][:, -1:]
    ref_top = initial_top
    ref_fine = cache_fine = initial_fine
    cache = None
    prefill_diff = 0.
    for i in range(prefix.size(1)):
        cached_top, cache = step(model.coarse_encoder, prefix[:, i:i+1], cache)
        prefill_diff = max(prefill_diff, float((cached_top - aux["coarse_states"][:, i:i+1]).abs().max()))
    counts = {"fine_encoder": 0, "chunker1": 0}
    def hook(key):
        def increment(*_):
            counts[key] += 1
        return increment
    hooks = [getattr(model, key).register_forward_hook(hook(key)) for key in counts]
    summary_max = state_max = logit_max = bottleneck_max = 0.
    histories = []
    try:
        for group in range(8):
            ref_tokens, ref_logits, ref_bottle = decode_meta(model, embedding, ref_top, ref_fine)
            new_tokens, new_logits, new_bottle = decode_meta(model, embedding, cached_top, cache_fine)
            assert torch.equal(ref_tokens, new_tokens), (seed, group)
            assert new_tokens.shape == (2, model.chunk1 * model.chunk2)
            logit_max = max(logit_max, float((ref_logits - new_logits).abs().max()))
            bottleneck_max = max(bottleneck_max, float((ref_bottle - new_bottle).abs().max()))
            ref_summary = model.chunker2(ref_bottle)
            new_summary = model.chunker2(new_bottle)
            summary_max = max(summary_max, float((ref_summary - new_summary).abs().max()))
            prefix = torch.cat([prefix, ref_summary], dim=1)
            ref_top = model.coarse_encoder(prefix)[:, -1:]
            old = cache
            cached_top, cache = step(model.coarse_encoder, new_summary, cache)
            assert cache.k.size(2) == old.k.size(2) + 1
            assert torch.equal(cache.k[:, :, :-1], old.k) and torch.equal(cache.v[:, :, :-1], old.v)
            assert torch.isfinite(cache.k).all() and torch.isfinite(cache.v).all()
            state_max = max(state_max, float((ref_top - cached_top).abs().max()))
            cache_fine, ref_fine = new_bottle[:, -1:], ref_bottle[:, -1:]
            histories.append({"tokens": new_tokens.tolist(), "groups_cached": cache.k.size(2)})
    finally:
        for handle in hooks:
            handle.remove()
    assert list(counts.values()) == [0, 0], counts
    assert max(prefill_diff, summary_max, state_max, logit_max, bottleneck_max) < 2e-5
    return dict(seed=seed, prompt_groups=3, generated_groups=8, generated_tokens_per_sequence=32,
                prefill_max=prefill_diff, summary_max=summary_max, state_max=state_max,
                bottleneck_max=bottleneck_max, logit_max=logit_max, lower_encoder_calls=counts,
                cache_shape=list(cache.k.shape), trace=histories)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    print(json.dumps(dict(python=platform.python_version(), torch=torch.__version__,
                          device="cpu", seeds=[test(seed) for seed in (11, 37, 89)]),
                     indent=2, allow_nan=False))
