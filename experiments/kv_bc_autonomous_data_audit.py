import argparse
from pathlib import Path
import hashlib
import json

import torch
import kv_bc_autonomous_curriculum as e

def inspect(root):
    torch.set_num_threads(1)
    tr=[e.read(root,idn) for idn in (11,174)]
    corpus=[e.encode([t])[0] for t in tr]
    dev=e.read(root,36)
    suites={}
    for w in (40,64):
        t=e.carrier_rows(dev,192,w,15743+36*31+w,tr)
        x,y,near,hard=e.fixtures(t,torch.Generator().manual_seed(581099+36*13+w),3,True)
        all_prompts={bytes(row) for batch in x for row in batch.tolist()}
        assert len(all_prompts)==7*192
        assert not torch.equal(x[0],x[4]) and torch.equal(x[0][:,:-4],x[4][:,:-4])
        assert all(torch.equal(batch[:,-8:],x[0][:,-8:]) for batch in x[1:4])
        assert all(not (x[6][i,:-4] == x[6][i,-2]).any() for i in range(len(near)))
        suites[w]=(all_prompts,dict(near=int(near.sum()),far=int((~near).sum()),
            deliberately_confusable=int(hard.sum()),distinct_prompts=len(all_prompts)))
    reports={}
    for seed in e.SEEDS:
        g=torch.Generator().manual_seed(seed)
        digest=hashlib.sha256()
        n=targets=pc=0; found={w:0 for w in suites}; n40=0
        for i in range(e.STEPS):
            k=1 if i<120 else 2 if i<280 else 3
            plain=i%8==7
            w=24 if i<120 else 32 if i<280 else (32,40,48)[(i//8)%3]
            if plain:
                w=24
            extra=8 if plain else 0
            source=corpus[i%3==0]
            ix=torch.randint(len(source)-w-extra+1,(e.BATCH,),generator=g)
            data=source[ix[:,None]+torch.arange(w+extra)[None,:]]
            if plain:
                x,y=data[:,:w],data[:,w:]
                mask=torch.ones_like(y,dtype=torch.bool)
            else:
                x,y,mask=e.fixtures(data,g,k)
                n+=len(y)
            pc+=x.numel(); targets+=int(mask.sum())
            for arr in (x,y,mask):
                digest.update(bytes(arr.flatten().tolist()))
            if w in suites and not plain:
                found[w]+=sum(bytes(row) in suites[w][0] for row in x.tolist())
                if w==40:n40+=len(x)
        assert found=={40:0,64:0}
        reports[seed]=dict(target_chars=targets,prompt_chars=pc,coded_rows=n,train_width40_rows=n40,ordered_batch_sha256=digest.hexdigest(),exact_prompt_overlap=found)
    return dict(dev={w:p[1] for w,p in suites.items()},train=reports)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    print(json.dumps(inspect(p.parse_args().data),indent=2,allow_nan=False))
