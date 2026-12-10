"""v0.7 functional check: held-out context-conditioned retrieval, greedy outputs."""
import argparse
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

from looped_photon_v07_model import LoopedPhotonLM

LABELS=("ASK_A","ASK_B","RED","BLUE","GREEN","GOLD","SEP","FILL1","FILL2","ANSWER","END")


def dataset(n, seed):
    g=torch.Generator().manual_seed(seed)
    values=torch.randint(2,6,(n,2),generator=g)
    values[:,1]=torch.where(values[:,1]==values[:,0],2+(values[:,1]-1)%4,values[:,1])
    noise=torch.randint(6,9,(n,8),generator=g)
    sep=torch.full((n,1),6)
    n1,n2,n3,n4,n5,n6,n7,n8=noise.split(1,1)
    base=torch.cat((values[:,0:1],sep,n1,n2,values[:,1:2],sep,n3,n4,n5,n6,n7,n8),1)
    return base,values


def paired(base,values):
    stacked=base.repeat_interleave(2,0)
    q=torch.arange(2).repeat(base.shape[0]).unsqueeze(1)
    prompt=torch.cat((stacked,q),1)
    v=values.reshape(-1,1)
    target=torch.cat((torch.full_like(v,9),v,torch.full_like(v,10)),1)
    return prompt,target


@torch.no_grad()
def evaluate(model,base,values):
    model.eval()
    p,t=paired(base,values)
    y,_,end,trace=model.generate(p,3)
    expected=(t==y)
    # Second counterfactual: swap both bindings while holding selectors
    # and distractors fixed; exact bound answer should swap.
    swapped=base.clone()
    swapped[:,0],swapped[:,4]=base[:,4],base[:,0]
    p2,t2=paired(swapped,values.flip(1))
    y2,_,_,_=model.generate(p2,3)
    all_ok=expected.all(1)
    both_queries=all_ok.reshape(-1,2).all(1)
    return dict(prompts=len(p),value_accuracy=float(expected[:,1].float().mean()),
                full_exact=float(all_ok.float().mean()),both_queries_exact=float(both_queries.float().mean()),
                swapped_value_accuracy=float((t2[:,1]==y2[:,1]).float().mean()),
                exact_both_original_and_swapped=float((all_ok&(t2==y2).all(1)).float().mean()),
                trace=trace, examples=[dict(prompt=[LABELS[v] for v in p[i].tolist()],
                                           expected=[LABELS[v] for v in t[i].tolist()],
                                           actual=[LABELS[v] for v in y[i].tolist()])
                                        for i in range(min(6,len(p)))])


def run(steps=200,checkpoint=None):
    torch.manual_seed(7307)
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    m=LoopedPhotonLM(vocab=len(LABELS))
    train,tval=dataset(256,970)
    test,v=dataset(48,1177)
    train_distractors={tuple(r[[2,3,6,7,8,9,10,11]].tolist()) for r in train}
    use=[tuple(r[[2,3,6,7,8,9,10,11]].tolist()) not in train_distractors for r in test]
    test,v=test[use],v[use]
    before=evaluate(m,test,v)
    opt=torch.optim.AdamW(m.parameters(),lr=.003)
    g=torch.Generator().manual_seed(702)
    losses=[]
    m.train()
    for i in range(steps):
        idx=torch.randint(len(train),(16,),generator=g)
        p,t=paired(train[idx],tval[idx])
        log,_=m.score(p,t)
        loss=F.cross_entropy(log.flatten(0,1),t.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (i+1)%25==0:
            losses.append([i+1,float(loss.detach())])
            print(losses[-1],file=sys.stderr,flush=True)
    after=evaluate(m,test,v)
    if checkpoint is not None:
        torch.save({"state_dict":m.state_dict(),"config":{"vocab":len(LABELS),"depth":2,"rho":.5},
                    "labels":LABELS},checkpoint)
        saved=torch.load(checkpoint,map_location="cpu",weights_only=True)
        restored=LoopedPhotonLM(**saved["config"])
        restored.load_state_dict(saved["state_dict"],strict=True)
        assert evaluate(restored,test,v)==after
    print(json.dumps(dict(steps=steps, train_contexts=len(train), heldout_contexts=len(test),
                          guesses_uniform_value_chance=.25,query_blind_max_accuracy=.5,
                          parameter_count=sum(p.numel() for p in m.parameters()),
                          losses=losses,before=before,after=after,
                          checkpoint_exact_replay=checkpoint is not None),
                     ensure_ascii=False,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--steps",type=int,default=200)
    p.add_argument("--checkpoint",type=Path)
    a=p.parse_args()
    run(a.steps,a.checkpoint)
