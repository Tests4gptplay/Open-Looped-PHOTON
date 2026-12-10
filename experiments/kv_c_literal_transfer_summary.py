"""Apply the precommitted known-address gate to archived literal strings."""
import argparse
import json
from pathlib import Path
from statistics import mean

from kv_c_literal_transfer import BOOKS, SEEDS, STEPS, TEST_N


def measure(d,near=None):
    obs={k:v for k,v in d.items()}
    n=len(obs['near'])
    assert n==TEST_N and sum(obs['near'])==n//2
    selected=[i for i,z in enumerate(obs['near']) if near is None or z==near]
    def eq(x,y):return [a==b for a,b in zip(x,y,strict=True)]
    def pair(x,y):return [a and b for a,b in zip(x,y,strict=True)]
    y=obs['expected'];p=obs['decoded']
    assert all(sum(a!=b for a,b in zip(x,y,strict=True))==1 for x,y in zip(y[0],y[1],strict=True))
    ok=eq(y[0],p[0]); one=pair(ok,eq(y[1],p[1])); whole=pair(ok,eq(y[2],p[2]))
    keep=eq(p[0],p[3])
    assert ok==d['exact'] and one==d['single_pair'] and whole==d['independent_pair'] and keep==d['decoy_same']
    def score(x):return mean(x[i] for i in selected)
    good=[i for i in selected if ok[i]]
    return dict(exact=score(ok),single_pair=score(one),independent_pair=score(whole),
        decoy_preservation=mean(keep[i] for i in good) if good else None,
        wrong=score(eq(y[0],d['wrong'])),zero=score(eq(y[0],d['zero'])),n=len(selected))


def gate(q):
    return (q['single_pair']>=.60 and (q['decoy_preservation'] or 0)>=.90
            and max(q['wrong'],q['zero'])<=.02)


def compute(root,arm):
    rs=[json.loads((root/f'{arm}-{s}.json').read_text()) for s in SEEDS]
    assert all(d['arm']==arm and d['seed']==s and d['fit']['steps']==STEPS and not d['smoke'] for d,s in zip(rs,SEEDS,strict=True))
    assert len({(d['writer'],d['fit_hash'],d['backbone_params'],d['decoder_params']) for d in rs})==1
    out={}; common=set(SEEDS)
    for book in map(str,BOOKS):
        out[book]={}
        for mode in ('real','pseudo'):
            ds=[x['results'][book][mode] for x in rs]
            assert len({x['fixture_sha'] for x in ds})==1
            reps={s:{k:measure(z,side) for k,side in (('all',None),('far',False),('near',True))}
                for z,s in zip(ds,SEEDS,strict=True)}
            passing=[s for s,x in reps.items() if gate(x['all'])]
            common.intersection_update(passing)
            out[book][mode]=dict(seeds=reps,passing=passing,fixture_sha=ds[0]['fixture_sha'])
    return dict(arm=arm,gate=len(common)>=2,common_passing=sorted(common),panels=out,
        writer=rs[0]['writer'],fit_hash=rs[0]['fit_hash'],params={k:rs[0][k] for k in ('backbone_params','decoder_params')},
        order_by_seed={r['seed']:r['fit']['index_sha'] for r in rs})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dir',type=Path)
    p.add_argument('--arm',choices=('small','wide'),required=True)
    a=p.parse_args()
    print(json.dumps(compute(a.dir,a.arm),indent=2,allow_nan=False))
