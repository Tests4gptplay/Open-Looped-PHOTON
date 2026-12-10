"""Recount raw C narrative outputs and apply the frozen natural-transfer gate."""
import argparse
import json
from pathlib import Path
from statistics import mean

from kv_c_narrative_retrieval import BOOKS, HELD, SEEDS, TRAIN, WIDTH


def measure(p,arm,near=None):
    r=p[arm]
    subset=[i for i,x in enumerate(p['near']) if near is None or near==x]
    valid=[i for i in subset if r['exact'][i]]
    out={k:mean(r[k][i] for i in subset)
         for k in ('exact','joint','target_edit','query_flip','missing_role','deleted_answer')}
    out['decoy_conditional']=mean(r['decoy_preserved'][i] for i in valid) if valid else None
    if arm=='on':
        out['route']=mean(r['route'][0][i] for i in subset)
        out['null_missing_role']=mean(r['route'][4][i] for i in subset)
        out['null_deleted_answer']=mean(r['route'][5][i] for i in subset)
        out['correct_group']=mean(p['chosen'][0][i] != WIDTH and
            p['chosen'][0][i]//4==p['addresses'][0][i]//4 for i in subset)
    return out


def verify(p):
    n=len(p['near'])
    assert n==128 and sum(p['near'])==64
    y=p['expected']
    allowed={w+'.' for w in HELD}
    assert all(set(row)<=allowed for row in y[:4])
    assert all(a!=b and a!=c for a,b,c in zip(*y[:3],strict=True))
    eq=lambda x,y:[a==b for a,b in zip(x,y,strict=True)]
    both=lambda *ls:[all(a) for a in zip(*ls,strict=True)]
    for label in ('on','off','oracle'):
        r=p[label]; gen=r['generated']
        x0,x1,x2=[eq(gold,pred) for gold,pred in zip(y[:3],gen[:3],strict=True)]
        assert r['exact']==x0 and r['target_edit']==both(x0,x1)
        assert r['joint']==both(x0,x1,x2) and r['query_flip']==both(x0,x2)
        assert r['decoy_preserved']==eq(gen[0],gen[3])
        assert r['missing_role']==[t[0]=='.' for t in gen[4]]
        assert r['deleted_answer']==[t[0]=='.' for t in gen[5]]
    assert p['on']['route']==[eq(a,b) for a,b in zip(p['addresses'],p['chosen'],strict=True)]


def compute(root):
    models=[json.loads((root/f'{s}.json').read_text()) for s in SEEDS]
    assert len({m['writer_sha'] for m in models})==1
    assert len({m['training_sha'] for m in models})==1
    assert all(not m['smoke'] for m in models)
    data={};gates={}
    for ident in map(str,(36,*BOOKS)):
        data[ident]={}
        p=[m['results'][ident] for m in models]
        assert all(r['prose']['logits_and_tokens_identical'] for r in p) and len({r['prose']['first_nll'] for r in p})==1
        data[ident]['prose']=p[0]['prose']
        for mode in ('familiar','paraphrase'):
            panel=[v[mode] for v in p]
            for one in panel:verify(one)
            assert all((one['expected'],one['addresses'],one['near'],one['off'])==
                       (panel[0]['expected'],panel[0]['addresses'],panel[0]['near'],panel[0]['off']) for one in panel)
            data[ident][mode]=[dict(seed=y,stats={
                stratum:{a:measure(one,a,p) for a in ('on','off','oracle')}
               for stratum,p in (('all',None),('near',True),('far',False))}) for y,one in zip(SEEDS,panel,strict=True)]
        passes=[]
        for rec in data[ident]['familiar']:
            z=rec['stats']['all']; a=z['on']
            if (a['joint']>=.30 and a['joint']-z['off']['joint']>=.15 and a['route']>=.80
                and (a['decoy_conditional'] or 0)>=.90
                and min(a['missing_role'],a['deleted_answer'])>=.85):
                passes.append(rec['seed'])
        gates[ident]=passes
    common=sorted(set.intersection(*(set(gates[str(i)]) for i in BOOKS)))
    return dict(gate=len(common)>=2,held_passing_common_seeds=common,individual=gates,books=data,
        train_names=len(TRAIN),held_names=len(HELD),head_parameters=models[0]['head_parameters'],
        writer_sha=models[0]['writer_sha'],training_sha=models[0]['training_sha'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('results',type=Path)
    print(json.dumps(compute(p.parse_args().results),indent=2,allow_nan=False))
