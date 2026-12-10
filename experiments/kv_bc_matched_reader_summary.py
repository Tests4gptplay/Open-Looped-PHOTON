"""Frozen decision rule, computed from actual saved generated strings and route IDs."""
import argparse
import json
from pathlib import Path
import random
from statistics import mean

from kv_bc_matched_reader import IDS, SEEDS, STEPS

SCORES=('route','exact','joint','oracle_exact','oracle_joint','wrong_exact','absent_route','absent_stop',
        'decoy_unchanged','first_slot_changed','boundary_pair_oracle','boundary_pair_routed')


def separate(raw,position=None):
    kept=[i for i,x in enumerate(raw['near']) if position is None or x==position]
    hits=[i for i in kept if raw['exact'][i]]
    return {k:mean(raw[k][i] for i in kept) for k in SCORES} | {
        'decoy_retention_given_correct':mean(raw['decoy_unchanged'][i] for i in hits) if hits else None,
        'field_pairs':[mean(q[i] for i in kept) for q in raw['field_pairs']],
        'key_flip':mean(raw['key_flip'][i] for i in kept),
    }


def samples(arm_sets,metric):
    b,c=arm_sets
    by_seed=[[int(q)-int(p) for p,q in zip(u[metric],v[metric],strict=True)] for u,v in zip(b,c,strict=True)]
    paired=[mean(values) for values in zip(*by_seed,strict=True)]
    g=random.Random(99119)
    n=len(paired)
    approx=sorted(mean(paired[g.randrange(n)] for _ in range(n)) for _ in range(5000))
    return dict(C_minus_B=mean(paired),bootstrap95=[approx[125],approx[4874]],per_seed=[mean(t) for t in by_seed])


def read(root):
    data={}
    for a in 'BC':
        data[a]=[]
        for s in SEEDS:
            d=json.loads((root/f'{a}-{s}.json').read_text())
            assert d['arm']==a and d['seed']==s and not d['smoke'] and d['frozen']
            assert d['training']['steps']==STEPS
            for book in d['results'].values():
                for r in book.values():
                    y=r['expected']; p=r['generated']; pred0=p[0]; true0=y[0]
                    assert len(p)==7 and len(y)==5
                    eq=lambda u,v:[a==b for a,b in zip(u,v,strict=True)]
                    joint=lambda *l:[all(a) for a in zip(*l,strict=True)]
                    acc=eq(pred0,true0)
                    edits=[joint(acc,eq(p[j+1],y[j+1])) for j in range(3)]
                    switch=joint(acc,eq(p[4],y[4]))
                    assert r['exact']==acc and r['field_pairs']==edits and r['key_flip']==switch
                    assert r['joint']==joint(*edits,switch)
                    assert r['absent_stop']==[z[0]=='.' for z in p[6]] and r['decoy_unchanged']==eq(p[0],p[5])
                    assert r['route']==eq(r['routed'][0],r['true_slots'][0])
                    assert r['absent_route']==eq(r['routed'][6],r['true_slots'][6])
            data[a].append(d)
    assert len({r['reader_params'] for a in data.values() for r in a})==1
    for b,c in zip(data['B'],data['C'],strict=True):
        assert b['reader_init_sha']==c['reader_init_sha']
        assert b['training']['ordered_dataset_sha']==c['training']['ordered_dataset_sha']
        assert b['training']['updates_sha']==c['training']['updates_sha']
    return data


def compute(root):
    data=read(root)
    out={}
    for idn in map(str,IDS):
        out[idn]={}
        for w in ('40','64'):
            arms={a:[r['results'][idn][w] for r in data[a]] for a in 'BC'}
            assert len({r['fixture_sha'] for arm in arms.values() for r in arm})==1
            out[idn][w]={
                'scores':{a:[{k:separate(x,p) for k,p in (('all',None),('far',False),('near',True))}
                            for x in v] for a,v in arms.items()},
                'comparisons':{k:samples([arms['B'],arms['C']],k)
                               for k in ('joint','oracle_joint','route','boundary_pair_oracle','boundary_pair_routed')}}
    held=[out[str(i)]['40'] for i in IDS[1:]]
    decisions={}
    for criterion,metric,threshold in (('two_slot_reader','joint',.05),('one_slot_boundary','boundary_pair_routed',.20)):
        choices=[]
        for arm, sg in (('B',-1),('C',1)):
            good=True
            for x in held:
                m=x['comparisons'][metric]
                a=x['scores'][arm]
                lo=m['bootstrap95'][0] if sg==1 else -m['bootstrap95'][1]
                good &= (sg*m['C_minus_B']>=threshold and lo>0 and all(sg*k>0 for k in m['per_seed']))
                if criterion=='two_slot_reader':
                    good &= (mean(t['all']['joint'] for t in a)>=.50
                             and mean(t['all']['absent_stop'] for t in a)>=.95
                             and mean(t['all']['absent_route'] for t in a)>=.95
                             and mean(t['all']['decoy_retention_given_correct'] or 0 for t in a)>=.95)
            if good:
                choices.append(arm)
        assert len(choices)<=1
        decisions[criterion]=choices[0] if choices else None
    return dict(reader_params=data['B'][0]['reader_params'],decisions=decisions,panels=out)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('results',type=Path)
    print(json.dumps(compute(p.parse_args().results),indent=2,allow_nan=False))
