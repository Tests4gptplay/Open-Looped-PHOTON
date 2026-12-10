"""Apply the paired-backbone width decision rule to saved literal outputs."""
import argparse
import json
from pathlib import Path
from statistics import mean

from kv_c_backbone_scale import SEEDS, STEPS
from kv_c_literal_transfer import BOOKS
from kv_c_literal_transfer_summary import measure,gate


def compute(root):
    runs={a:[json.loads((root/f'{a}-{s}.json').read_text()) for s in SEEDS] for a in ('narrow','wide')}
    widths={};view={}
    for a,p in runs.items():
        assert len({(x['params'],x['readout_params'],x['contract']['kv_bytes_per_slot_per_example']) for x in p})==1
        widths[a]={k:p[0][k] for k in ('params','readout_params')}
        widths[a]['kv_bytes_per_slot']=p[0]['contract']['kv_bytes_per_slot_per_example']
        for s,r in zip(SEEDS,p,strict=True):
            assert r['seed']==s and r['arm']==a and not r['smoke']
            assert r['trace']['steps']==STEPS and r['final']!=r['initial']
            assert r['contract']['earlier_slots_unchanged'] and r['contract']['native_replay_exact']
    for a,b in zip(*runs.values(),strict=True):
        assert a['fit_hash']==b['fit_hash'] and a['trace']['index_sha']==b['trace']['index_sha']
    full={a:True for a in runs}; width_win=True
    for i in map(str,BOOKS):
        view[i]={}
        for kind in ('real','pseudo'):
            v={a:[x['results'][i][kind] for x in rs] for a,rs in runs.items()}
            assert len({x['fixture_sha'] for panel in v.values() for x in panel})==1
            rows={a:{s:{key:measure(z,side) for key,side in (('all',None),('far',False),('near',True))}
                     for s,z in zip(SEEDS,part,strict=True)} for a,part in v.items()}
            gap={s:rows['wide'][s]['all']['single_pair']-rows['narrow'][s]['all']['single_pair'] for s in SEEDS}
            for a,x in rows.items():
                full[a]&=all(gate(v['all']) for v in x.values())
            width_win&=(mean(gap.values())>=.10 and all(d>0 for d in gap.values()))
            view[i][kind]=dict(arms=rows,wide_minus_narrow=gap,average_width_gain=mean(gap.values()))
    return dict(absolute_gate=full,practical_width_advantage=width_win,model=widths,
                data_sha=runs['narrow'][0]['fit_hash'],panels=view)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run_dir',type=Path)
    a=p.parse_args()
    print(json.dumps(compute(a.run_dir),indent=2,allow_nan=False))
