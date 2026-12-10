"""Single binding: query a far key vs near position, greedy and counterfactual."""
import json, sys, argparse
from pathlib import Path
import torch
from torch.nn import functional as F
from looped_photon_v07_model import LoopedPhotonLM
from looped_photon_v07_context_task import dataset


def prompt_and_target(base, values, slot):
    prompt=torch.cat((base,torch.zeros_like(values[:,:1])),1)
    val=values[:,slot:slot+1]
    target=torch.cat((torch.full_like(val,9),val,torch.full_like(val,10)),1)
    return prompt,target


@torch.no_grad()
def evaluate(model,base,values,slot):
    model.eval()
    p,t=prompt_and_target(base,values,slot)
    y,_,_,_=model.generate(p,3)
    swapped=base.clone()
    swapped[:,0],swapped[:,4]=base[:,4],base[:,0]
    p2,t2=prompt_and_target(swapped,values.flip(1),slot)
    y2,_,_,_=model.generate(p2,3)
    full=(y==t).all(1); full2=(y2==t2).all(1)
    return dict(contexts=len(base),value_correct=int((t[:,1]==y[:,1]).sum()),
                exact=int(full.sum()), swapped_exact=int(full2.sum()),
                exact_both=int((full & full2).sum()))


def main(slot,steps,weight):
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.manual_seed(3701)
    m=LoopedPhotonLM()
    train,v=dataset(320,5948)
    test,tv=dataset(96,6719)
    ix=[2,3,6,7,8,9,10,11]
    seen={tuple(r[ix].tolist()) for r in train}
    hold=[tuple(r[ix].tolist()) not in seen for r in test]
    test,tv=test[hold],tv[hold]
    before=evaluate(m,test,tv,slot)
    m.train()
    opt=torch.optim.AdamW(m.parameters(), lr=.003)
    g=torch.Generator().manual_seed(172)
    progression=[]
    for i in range(steps):
        batch=torch.randint(len(train),(24,),generator=g)
        p,t=prompt_and_target(train[batch],v[batch],slot)
        l,_=m.score(p,t)
        loss=F.cross_entropy(l.flatten(0,1),t.flatten())
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (i+1)%50==0:
            progression.append([i+1,float(loss.detach())])
            print(progression[-1],file=sys.stderr,flush=True)
    after=evaluate(m,test,tv,slot)
    if weight:
        torch.save({"state_dict":m.state_dict(),"config":{"vocab":11,"depth":2,"rho":.5},
                    "answer_position":slot},weight)
        state=torch.load(weight,weights_only=True,map_location="cpu")
        loaded=LoopedPhotonLM(**state["config"])
        loaded.load_state_dict(state["state_dict"],strict=True)
        assert evaluate(loaded,test,tv,slot)==after
    print(json.dumps(dict(slot=slot,steps=steps,train_contexts=len(train),before=before,after=after,
                          loss=progression,checkpoint_exact_replay=bool(weight)),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--slot",type=int,choices=[0,1],default=0)
    p.add_argument("--steps",type=int,default=300)
    p.add_argument("--checkpoint",type=Path)
    a=p.parse_args()
    main(a.slot,a.steps,a.checkpoint)
