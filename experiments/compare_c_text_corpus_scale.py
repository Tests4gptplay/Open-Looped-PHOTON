"""Compare common training milestones without treating token windows as model seeds."""
import argparse
import json
import random
import statistics as st
from pathlib import Path

def compare(x,y):
    assert (x['manifest_sha256'],x['context'],x['parameters'])==(y['manifest_sha256'],y['context'],y['parameters'])
    assert x['refinements']==0 and y['refinements']==2
    for a,b in zip(x['trace'],y['trace']):
        assert (a['update'],a['input_sha256'])==(b['update'],b['input_sha256'])
    out=[]
    last_direction=0
    keys=sorted(set(x['evaluations'])&set(y['evaluations']),key=int)
    assert keys and keys[0]=='0'
    for k in keys:
        a,b=x['evaluations'][k],y['evaluations'][k]
        init_a,init_b=x['evaluations']['0'],y['evaluations']['0']
        assert a['trained_tokens']==b['trained_tokens']
        ids=sorted(a['by_book'])
        assert ids==sorted(b['by_book'])==sorted(init_a['by_book'])==sorted(init_b['by_book'])
        groups={}
        for n in ids:
            ax,bx,ia,ib=[r['by_book'][n]['window_nll'] for r in (a,b,init_a,init_b)]
            groups[n]=[(yb-xa)-(zi-ui) for xa,yb,ui,zi in zip(ax,bx,ia,ib,strict=True)]
        mean={n:st.mean(group) for n,group in groups.items()}
        avg=st.mean(mean.values())
        rng=random.Random(82555)
        # Conditional on these four books and this pair of checkpoints;
        # samples paired windows within each book (not an across-seed significance test).
        draw=sorted(st.mean(st.mean(rng.choices(v,k=len(v))) for v in groups.values()) for _ in range(2500))
        lo,hi=draw[int(len(draw)*.025)],draw[int(len(draw)*.975)]
        sig=-1 if hi<0 and avg<=-.03 and sum(v<0 for v in mean.values())>=3 else (
              1 if lo>0 and avg>=.03 and sum(v>0 for v in mean.values())>=3 else 0)
        out.append(dict(updates=int(k),matched_tokens=a['trained_tokens'],no_loop_active_s=a['active_train_s'],
            loop_active_s=b['active_train_s'],loop_minus_no_loop_nll_change=avg,
            per_book_nll_change_difference=mean,paired_window_interval_conditional=[lo,hi],
            tentative_direction=sig,repeated_direction=bool(sig and last_direction==sig)))
        last_direction=sig
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('r0',type=Path)
    p.add_argument('r2',type=Path)
    a=p.parse_args()
    docs=[json.loads(f.read_text()) for f in (a.r0,a.r2)]
    print(json.dumps(compare(*docs),indent=2,allow_nan=False))
