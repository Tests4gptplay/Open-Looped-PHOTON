"""Same 1,536 examples and AdamW trajectory; 1,100 versus 3,300 updates."""
import argparse
import json
from pathlib import Path
from statistics import mean
import torch

from kv_anchor_suffix_tune import novel
from kv_bc_matched_reader import (
    SEEDS, STEPS, TRAIN_SIZE, HELD_SIZE, Reader, backbone, digest, encode, evaluate,
    features, fit, read, state_sha, training_pool,
)
from kv_bc_matched_reader_summary import separate, samples

END=3300
HELD={
    2554:'4a84a709a6e355f5fa555c7276c8a90125eb9d06f63bc8663410c3d1297eb688',
    2600:'2d5bb2ad5f422765e714617e21fa31bbaf8958aa79682c86fca6660fcc5d1b2b',
}


def run(a):
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.use_deterministic_algorithms(True)
    texts=[read(a.data,i) for i in (11,174)]
    m,parent=backbone(a.arm,a.seed)
    parent_state=state_sha(m)
    size=features(m,encode([' a a a a a a a a a a a a'])).size(-1)
    torch.manual_seed(a.seed+85523)
    net=Reader(size)
    old=Reader(size)
    ck=torch.load(a.original,weights_only=True,map_location='cpu')
    assert (ck['parent_sha'],ck['arm'],ck['seed'])==(parent,a.arm,a.seed)
    old.load_state_dict(ck['reader'],strict=True)
    target=state_sha(old)
    passed=False
    def checkpoint(step,head):
        nonlocal passed
        if step==STEPS:
            assert state_sha(head)==target
            passed=True
    dataset,sha=training_pool(m,texts,a.seed,TRAIN_SIZE)
    meta=fit(net,dataset,a.seed,False,max_steps=END,step_check=checkpoint)
    assert passed and state_sha(m)==parent_state
    if a.save:
        torch.save(dict(parent_sha=parent,arm=a.arm,seed=a.seed,steps=END,reader=net.state_dict()),a.save)
    scores={}
    for ident, sha256 in HELD.items():
        book=novel(a.data/f'{ident}.txt',sha256)
        scores[ident]={}
        for w in (40,64):
            # Identical renderer, context and seed at both checkpoints.
            d={str(t):evaluate(m,h.eval(),book,ident,texts,HELD_SIZE,w) for t,h in ((STEPS,old),(END,net))}
            assert len({x['fixture_sha'] for x in d.values()})==1
            scores[ident][w]=d
    return dict(arm=a.arm,seed=a.seed,parent=parent,replayed_prefix_exact=passed,ordered_dataset_sha=sha,
                training=meta,scores=scores,torch=str(torch.__version__))


def aggregate(root):
    runs={a:[json.loads((root/f'{a}-{s}.json').read_text()) for s in SEEDS] for a in 'BC'}
    for s,b,c in zip(SEEDS,runs['B'],runs['C'],strict=True):
        assert b['seed']==c['seed']==s and b['arm']=='B' and c['arm']=='C'
        assert b['replayed_prefix_exact'] and c['replayed_prefix_exact']
        assert b['ordered_dataset_sha']==c['ordered_dataset_sha']
        assert b['training']['updates_sha']==c['training']['updates_sha']
    out={}
    for i in map(str,HELD):
        out[i]={}
        for w in ('40','64'):
            by_stage={}
            for z in map(str,(STEPS,END)):
                arms={a:[r['scores'][i][w][z] for r in side] for a,side in runs.items()}
                assert len({x['fixture_sha'] for arm in arms.values() for x in arm})==1
                by_stage[z]=dict(
                    arm={a:[{s:separate(row,p) for s,p in (('all',None),('far',False),('near',True))} for row in rows]
                         for a,rows in arms.items()},
                    gap={k:samples([arms['B'],arms['C']],k) for k in ('joint','route','boundary_pair_routed','absent_route')})
            out[i][w]=by_stage
    decisions={}
    for z in map(str,(STEPS,END)):
        passing=[]
        for arm,sign in (('B',-1),('C',1)):
            wins=True
            for i in map(str,HELD):
                st=out[i]['40'][z]
                q=st['gap']['joint']; bound=q['bootstrap95'][0] if sign==1 else -q['bootstrap95'][1]
                stats=st['arm'][arm]
                wins &= (sign*q['C_minus_B']>=.05 and bound>0 and all(sign*x>0 for x in q['per_seed'])
                         and mean(x['all']['joint'] for x in stats)>=.50
                         and all(mean(x['all'][key] or 0 for x in stats)>=.95
                                 for key in ('absent_route','absent_stop','decoy_retention_given_correct')))
            if wins:
                passing.append(arm)
        assert len(passing)<=1
        decisions[z]=passing[0] if passing else None
    return dict(decisions=decisions,panels=out)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('--arm',choices=('B','C'))
    p.add_argument('--seed',type=int,choices=SEEDS)
    p.add_argument('--original',type=Path)
    p.add_argument('--save',type=Path)
    p.add_argument('--aggregate',action='store_true')
    args=p.parse_args()
    print(json.dumps(aggregate(args.data) if args.aggregate else run(args),indent=2 if args.aggregate else None,allow_nan=False))
