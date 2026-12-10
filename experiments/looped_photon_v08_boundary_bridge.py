"""Matched v0.7 character-LM ablation: only the first G1 query sees token t-1."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

from looped_photon_v05_recgen_cache import next_local
from looped_photon_v07_model import Decision, LoopedPhotonLM, differentiable_step
from looped_photon_v07_char_lm import VOCAB, baseline, corpus, encode, eval_model, samples, windows


class BoundaryBridge(LoopedPhotonLM):
    def predict(self,s,depth=None):
        # Empty and all non-boundary calls use the original implementation.
        pos=s.pending.shape[1]
        if pos % self.core.chunk1 or (not pos and not s.previous.numel()):
            return super().predict(s,depth)
        depth=self.depth if depth is None else depth
        if depth < 1:
            raise ValueError("depth must be positive")
        b=s.pending.shape[0]
        x=self.embed.weight.new_zeros(b,2*self.group,self.core.d0)
        if s.previous.numel():
            x[:,:self.group]=self.embed(s.previous)
        if pos:
            x[:,self.group:self.group+pos]=self.embed(s.pending)
        aux=self.hierarchy(x,depth)
        top,_=differentiable_step(self.core.coarse_encoder,aux["coarse_summaries"][:,-1:],s.kv)
        if s.kv is None:
            top=top+s.top
        condition=self.core.converter2(top)
        fine=condition.new_empty(b,0,self.core.d1)
        for _ in range(self.core.chunk2):
            fine=torch.cat((fine,next_local(self.core.decoder2,condition,fine)),1)
        slot=pos//self.core.chunk1
        previous_parent=s.fine if slot==0 else fine[:,slot-1:slot]
        prefix=self.core.converter1(previous_parent+0.25*fine[:,slot:slot+1])
        previous=s.pending[:,-1:] if pos else s.previous[:,-1:]
        hidden=first_local(self.core.decoder1,prefix,self.embed(previous))
        return Decision(s,self.core.lm_head(hidden),fine,hidden)


def first_local(decoder,prefix,previous_embedding):
    """As v0.7 G1 at j=0, except previous observed token replaces zero."""
    x=torch.cat((prefix[:,0],previous_embedding),1)
    mask=decoder.causal_mask(x.shape[1],x.device)
    return decoder.norm(x[:,-1:]+decoder.block(x,src_mask=mask)[:,-1:])


@torch.no_grad()
def isolate(bridge,p,t):
    bridge.eval()
    base=LoopedPhotonLM(vocab=len(VOCAB)).eval()
    base.load_state_dict(bridge.state_dict(),strict=True)
    s=bridge.prefill(p)
    boundary=[]
    non_boundary=[]
    bottleneck=[]
    # Force the same accepted token sequence through one immutable history;
    # compare cloned weights before scoring or accepting the next token.
    for j in range(t.size(1)):
        a=base.predict(s)
        b=bridge.predict(s)
        diff=float((a.logits-b.logits).abs().max())
        (boundary if s.pending.shape[1]%bridge.core.chunk1==0 else non_boundary).append(diff)
        bottleneck.append(float((a.bottleneck-b.bottleneck).abs().max()))
        sa=base.accept(s,a,t[:,j:j+1])
        sb=bridge.accept(s,b,t[:,j:j+1])
        if sa.kv is not None:
            assert torch.equal(sa.kv.k,sb.kv.k) and torch.equal(sa.kv.v,sb.kv.v)
        s=sb
    assert min(boundary)>1e-6 and max(non_boundary)==0. and max(bottleneck)==0.
    return dict(boundary_delta=boundary,non_boundary_delta=non_boundary,bottleneck_delta=bottleneck)


@torch.no_grad()
def score_positions(model,t,ctx):
    model.eval()
    h=torch.cat([model.score(b[:,:ctx],b[:,ctx:])[0] for b in t.split(16)])
    y=t[:,ctx:]
    loss=-h.log_softmax(-1).gather(-1,y.unsqueeze(-1)).squeeze(-1)
    pos=torch.arange(ctx,ctx+y.shape[1])%model.group
    return [dict(ce=float(loss[:,pos==i].mean()),
                 acc=float((h.argmax(-1)[:,pos==i]==y[:,pos==i]).float().mean()))
            for i in range(model.group)]


@torch.no_grad()
def stream_contract(model,t,ctx):
    model.eval()
    p,y=t[:2,:ctx],t[:2,ctx:]
    ref,_=model.score(p,y)
    max_leak=0.
    for j in range(y.shape[1]):
        changed=y.clone()
        changed[:,j:]=(changed[:,j:]+7)%len(VOCAB)
        out,_=model.score(p,changed)
        max_leak=max(max_leak,float((ref[:,:j+1]-out[:,:j+1]).abs().max()))
    assert max_leak==0.
    new,log,end,trace=model.generate(p,15)
    rec,rs=model.score(p,new)
    assert torch.equal(log,rec)
    assert torch.equal(end.kv.k,rs.kv.k) and torch.equal(end.kv.v,rs.kv.v)
    assert end.commits==4 and end.kv.k.shape[2]==7
    return dict(max_future_leak=max_leak,greedy_replay_max=float((log-rec).abs().max()),
                generated=15,new_commits=end.commits,cache_slots=end.kv.k.shape[2],trace=trace)


def run(path,arm,seed,steps,checkpoint):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    context,new=13,8
    text,held=corpus(path)
    held_rows=windows(held,256,context+new,551,exclude=text)
    test=encode(held_rows)
    train=encode([text])[0]
    cls=BoundaryBridge if arm=="B" else LoopedPhotonLM
    m=cls(vocab=len(VOCAB))
    initial=eval_model(m,test,context)
    iso=isolate(m,test[:2,:context],test[:2,context:]) if arm=="B" else None
    opt=torch.optim.AdamW(m.parameters(),lr=.0025)
    g=torch.Generator().manual_seed(59031)
    batches=hashlib.sha256()
    init=hashlib.sha256()
    for k,v in m.state_dict().items():
        init.update(k.encode()+b"\0")
        init.update(bytes(v.detach().contiguous().reshape(-1).view(torch.uint8).tolist()))
    m.train()
    trajectory=[]
    for i in range(steps):
        starting=torch.randint(len(train)-context-new+1,(12,),generator=g)
        batches.update((",".join(str(k) for k in starting.tolist())+";").encode())
        seq=train[starting[:,None]+torch.arange(context+new)[None,:]]
        y=seq[:,context:]
        logits,_=m.score(seq[:,:context],y)
        loss=F.cross_entropy(logits.flatten(0,1),y.flatten())
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nnorm=torch.nn.utils.clip_grad_norm_(m.parameters(),2.0,error_if_nonfinite=True)
        opt.step()
        if (i+1)%100==0:
            point=[i+1,float(loss.detach()),float(nnorm)]
            trajectory.append(point)
            print(arm,seed,point,file=sys.stderr,flush=True)
    final=eval_model(m,test,context)
    phases=score_positions(m,test,context)
    generated=samples(m,held_rows,context)
    contract=stream_contract(m,test,context)
    if checkpoint:
        config=dict(vocab=len(VOCAB),depth=2,rho=.5)
        torch.save(dict(state_dict=m.state_dict(),config=config,alphabet=VOCAB,arm=arm,seed=seed),checkpoint)
        payload=torch.load(checkpoint,weights_only=True,map_location="cpu")
        assert payload["arm"]==arm
        other=cls(**payload["config"])
        other.load_state_dict(payload["state_dict"],strict=True)
        assert eval_model(other,test,context)==final and samples(other,held_rows,context)==generated
    print(json.dumps(dict(arm=arm,seed=seed,steps=steps,params=sum(p.numel() for p in m.parameters()),
                          init_sha256=init.hexdigest(),batch_sha256=batches.hexdigest(),
                          initial=initial,final=final,phases=phases,
                          baselines=baseline(train,test,context),samples=generated,
                          direct_effect=iso,contract=contract,train_trace=trajectory,
                          checkpoint_exact_replay=bool(checkpoint)),ensure_ascii=False,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("text",type=Path)
    p.add_argument("--arm",choices=("A","B"),required=True)
    p.add_argument("--seed",type=int,default=7407)
    p.add_argument("--steps",type=int,default=400)
    p.add_argument("--checkpoint",type=Path)
    a=p.parse_args()
    run(a.text,a.arm,a.seed,a.steps,a.checkpoint)
