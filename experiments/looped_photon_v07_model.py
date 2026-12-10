"""Executable v0.7 two-level Looped-PHOTON candidate, not a Qwen model."""
from dataclasses import dataclass, replace
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

from looped_photon_hierarchy_chain_v04 import LoopedPhotonHierarchyPrototype
from looped_photon_v05_recgen_cache import KV, next_local
from looped_photon_v06_causal_fixed_point import iteration


@dataclass(frozen=True)
class Stream:
    kv: KV | None
    top: torch.Tensor
    fine: torch.Tensor
    previous: torch.Tensor
    pending: torch.Tensor
    commits: int = 0


@dataclass(frozen=True)
class Decision:
    source: Stream
    logits: torch.Tensor
    bottleneck: torch.Tensor
    token_hidden: torch.Tensor


def differentiable_step(encoder, a, cache):
    """Single-query F2, same projections as v0.5, with autograd enabled."""
    block, attn = encoder.block, encoder.block.self_attn
    b, n, d = a.shape
    assert n == 1 and block.norm_first and attn.dropout == 0.0
    h = attn.num_heads
    q, k, v = (t.reshape(b, 1, h, d//h).transpose(1, 2) for t in
               F.linear(block.norm1(a), attn.in_proj_weight, attn.in_proj_bias).chunk(3, dim=-1))
    if cache is not None:
        k, v = torch.cat((cache.k, k), 2), torch.cat((cache.v, v), 2)
    z = F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(b,1,d)
    x = a + attn.out_proj(z)
    y = x + block.linear2(block.activation(block.linear1(block.norm2(x))))
    return encoder.norm(a+y), KV(k,v)


class LoopedPhotonLM(nn.Module):
    def __init__(self, vocab=11, depth=2, rho=0.5):
        super().__init__()
        if depth < 1 or not 0.0 <= rho < 1.0:
            raise ValueError("invalid depth or rho")
        self.core = LoopedPhotonHierarchyPrototype(vocab=vocab)
        self.embed = nn.Embedding(vocab, self.core.d0)
        self.depth, self.rho = depth, rho
        self.group = self.core.chunk1*self.core.chunk2

    def hierarchy(self,x,depth):
        state=self.core.initial_chain_state(x)
        for _ in range(depth):
            state, aux=iteration(self.core,x,state,self.rho)
        return aux

    def prefill(self,prompt):
        if prompt.ndim != 2 or prompt.dtype != torch.long:
            raise ValueError("prompt is a batch of token IDs")
        b,n=prompt.shape
        empty=prompt[:,:0].clone()
        end=n-n%self.group
        state=Stream(None,self.core.start_coarse.expand(b,1,-1),self.core.start_fine.expand(b,1,-1),
                     empty,empty)
        if end:
            aux=self.hierarchy(self.embed(prompt[:,:end]),self.depth)
            kv=None
            for i in range(end//self.group):
                top,kv=differentiable_step(self.core.coarse_encoder,aux["coarse_summaries"][:,i:i+1],kv)
            state=Stream(kv,top,aux["fine_reconstruction"][:,-1:],
                         prompt[:,end-self.group:end].clone(),empty)
        # Consume a partial prompt through the same observed-prefix state machine.
        for i in range(end,n):
            state=self.accept(state,self.predict(state),prompt[:,i:i+1])
        return state

    def predict(self,s,depth=None):
        depth=self.depth if depth is None else depth
        if depth < 1:
            raise ValueError("depth must be positive")
        pos=s.pending.shape[1]
        assert 0<=pos<self.group
        b=s.pending.shape[0]
        # Future positions have no input ID/embedding; their sentinel is fixed zero.
        # Two fixed-width scratch meta-contexts, independent of total history length.
        x=self.embed.weight.new_zeros(b,2*self.group,self.core.d0)
        if s.previous.numel():
            x[:,:self.group]=self.embed(s.previous)
        if pos:
            x[:,self.group:self.group+pos]=self.embed(s.pending)
        aux=self.hierarchy(x,depth)
        # F2 scratch query reads, never installs its returned K/V.
        top,_discard=differentiable_step(self.core.coarse_encoder,aux["coarse_summaries"][:,-1:],s.kv)
        # At an empty stream boundary, the learned parent is still available.
        if s.kv is None:
            top=top+s.top
        condition=self.core.converter2(top)
        fine=condition.new_empty(b,0,self.core.d1)
        for _ in range(self.core.chunk2):
            fine=torch.cat((fine,next_local(self.core.decoder2,condition,fine)),1)
        slot=pos//self.core.chunk1
        previous_parent=s.fine if slot==0 else fine[:,slot-1:slot]
        # Add a small *predicted* upper condition for this chunk (not its
        # teacher state); otherwise the first chunk bypasses the scratch loop.
        parent=previous_parent+0.25*fine[:,slot:slot+1]
        prefix=self.core.converter1(parent)
        first=slot*self.core.chunk1
        x_known=self.embed(s.pending[:,first:pos])
        hidden=next_local(self.core.decoder1,prefix,x_known)
        return Decision(s,self.core.lm_head(hidden),fine,hidden)

    def accept(self,s,decision,token):
        if decision.source is not s:
            raise ValueError("decision belongs to a different stream snapshot")
        if token.shape != (s.pending.shape[0],1) or token.dtype != torch.long:
            raise ValueError("accept expects one token per sequence")
        pending=torch.cat((s.pending,token),1)
        if pending.shape[1] < self.group:
            return replace(s,pending=pending)
        # Only accepted boundary writes global state. Not the scratch candidate:
        # commit the top-down decoder bottleneck through the original C2.
        summary=self.core.chunker2(decision.bottleneck)
        top,kv=differentiable_step(self.core.coarse_encoder,summary,s.kv)
        return Stream(kv,top,decision.bottleneck[:,-1:],pending,pending[:,:0],s.commits+1)

    def score(self,prompt,targets,with_aux=False):
        s=self.prefill(prompt)
        rows,token_rec,fine_rec=[],[],[]
        for j in range(targets.shape[1]):
            d=self.predict(s)
            token=targets[:,j:j+1]
            rows.append(d.logits)
            s2=self.accept(s,d,token)
            if with_aux:
                # Teacher information enters only the loss, after logits are formed.
                with torch.no_grad():
                    token_teacher=self.embed(token)
                token_rec.append((1-F.cosine_similarity(d.token_hidden,token_teacher,dim=-1)).mean())
                if s2.commits>s.commits:
                    with torch.no_grad():
                        teacher=self.core.fine_encoder(self.core.chunker1(self.embed(s2.previous)))
                    fine_rec.append((1-F.cosine_similarity(d.bottleneck,teacher,dim=-1)).mean())
            s=s2
        logits=torch.cat(rows,1)
        if not with_aux:
            return logits,s
        if not fine_rec:
            raise ValueError("joint objective needs at least one accepted group")
        return logits,s,torch.stack(token_rec).mean(),torch.stack(fine_rec).mean()

    @torch.no_grad()
    def generate(self,prompt,n):
        s=self.prefill(prompt)
        tokens,logits,trace=[],[],[]
        for _ in range(n):
            prev=s
            d=self.predict(s)
            chosen=d.logits.argmax(-1)
            s=self.accept(s,d,chosen)
            inc=int(s.pending.shape[1]==0)
            assert s.commits-prev.commits==inc
            assert slots(s)==slots(prev)+inc
            if not inc:
                assert s.kv is prev.kv
            elif prev.kv is not None:
                assert torch.equal(s.kv.k[:,:,:-1],prev.kv.k)
                assert torch.equal(s.kv.v[:,:,:-1],prev.kv.v)
            logits.append(d.logits)
            tokens.append(chosen)
            trace.append([s.commits,slots(s),s.previous.shape[1],s.pending.shape[1]])
        return torch.cat(tokens,1),torch.cat(logits,1),s,trace


def slots(s):
    return 0 if s.kv is None else s.kv.k.shape[2]


def data(n,seed):
    g=torch.Generator().manual_seed(seed)
    x=torch.randint(11,(n,13),generator=g)
    for i in range(5,x.shape[1]):
        x[:,i]=(x[:,i-1]+1)%11
    return x


@torch.no_grad()
def contracts(m,seq):
    m.eval()
    p,y=seq[:,:5],seq[:,5:]
    s=m.prefill(p)
    assert slots(s)==1 and s.pending.shape[1]==1
    before_k=s.kv.k.clone()
    before_v=s.kv.v.clone()
    d0=m.predict(s,1)
    d1=m.predict(s,3)
    loop_effect=float((d1.logits-d0.logits).abs().max())
    assert loop_effect>1e-6
    assert torch.equal(s.kv.k,before_k) and torch.equal(s.kv.v,before_v)
    try:
        m.accept(replace(s),d1,y[:,:1])
    except ValueError:
        pass
    else:
        raise AssertionError("stale decision accepted")
    a,_=m.score(p,y)
    protected=observed=0.
    for i in range(y.size(1)):
        alt=y.clone()
        alt[:,i:]=(alt[:,i:]+1)%11
        b,_=m.score(p,alt)
        protected=max(protected,float((a[:,:i+1]-b[:,:i+1]).abs().max()))
        if i+1<y.size(1):
            observed=max(observed,float((a[:,i+1:]-b[:,i+1:]).abs().max()))
    assert protected==0 and observed>1e-4
    gen,logits,end,tr=m.generate(p,15)
    replay,replay_end=m.score(p,gen)
    replay_delta=float((replay-logits).abs().max())
    assert torch.equal(replay,logits) and slots(replay_end)==slots(end)
    assert torch.equal(replay_end.kv.k,end.kv.k) and torch.equal(replay_end.kv.v,end.kv.v)
    # 1 partial prompt token + 15 generated tokens = 4 accepted meta-contexts.
    assert end.commits==4 and slots(end)==5 and end.pending.shape[1]==0
    assert max(t[2] for t in tr)<=m.group and max(t[3] for t in tr)<m.group
    return dict(loops_change_logits=loop_effect,protected_delta=protected,changed_past_delta=observed,
                teacher_replay_delta=replay_delta,generated=gen.tolist(),trace=tr,final_slots=slots(end))


def main(steps=60,out=None):
    torch.manual_seed(37)
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    m=LoopedPhotonLM()
    train=data(128,214)
    seen={tuple(r) for r in train[:,:5].tolist()}
    test=torch.stack([r for r in data(32,315) if tuple(r[:5].tolist()) not in seen])
    def losses(batch):
        log,_,r0,r1=m.score(batch[:,:5],batch[:,5:],True)
        ce=F.cross_entropy(log.flatten(0,1),batch[:,5:].flatten())
        acc=(log.argmax(-1)==batch[:,5:]).float().mean()
        return ce,r0,r1,acc
    before=contracts(m,test[:2])
    m.eval()
    with torch.no_grad():
        initial=[float(x) for x in losses(test)]
    m.train()
    opt=torch.optim.AdamW(m.parameters(),lr=.003)
    grad={}
    for step in range(steps):
        b=train[torch.randint(len(train),(8,))]
        ce,r0,r1,_=losses(b)
        loss=ce+.05*(r0+r1)
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if step==0:
            for name,block in m.named_modules():
                if name in ("embed","core.chunker1","core.fine_encoder","core.chunker2","core.coarse_encoder",
                            "core.converter1","core.converter2","core.decoder1","core.decoder2",
                            "core.fine_feedback_proj","core.coarse_feedback_proj","core.lm_head"):
                    x=[p.grad for p in block.parameters() if p.grad is not None]
                    assert x and all(torch.isfinite(v).all() for v in x)
                    grad[name]=sum(float(v.norm()) for v in x)
                    assert grad[name]>0, name
        opt.step()
        if (step+1)%20==0:
            print(f"step {step+1}: ce={float(ce.detach()):.4f}",file=sys.stderr,flush=True)
    after=contracts(m,test[:2])
    with torch.no_grad():
        final=[float(x) for x in losses(test)]
    assert final[0]<initial[0]
    if out is not None:
        torch.save({"state_dict":m.state_dict(),"config":{"vocab":11,"depth":2,"rho":.5}},out)
        saved=torch.load(out,weights_only=True,map_location="cpu")
        loaded=LoopedPhotonLM(**saved["config"])
        loaded.load_state_dict(saved["state_dict"],strict=True)
        assert contracts(loaded,test[:2])==after
    print(json.dumps(dict(parameters=sum(p.numel() for p in m.parameters()),grad=grad,steps=steps,
                          heldout=len(test),metrics=["token_ce","token_reconstruction","fine_reconstruction","accuracy"],
                          heldout_before=initial,heldout_after=final, before=before,after=after,
                          checkpoint_exact_replay=out is not None),indent=2,allow_nan=False))


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--steps",type=int,default=60)
    p.add_argument("--checkpoint",type=Path)
    args=p.parse_args()
    main(args.steps,args.checkpoint)
