"""Verify the delivered checkpoint and actual opt-in API against the recorded run."""
import argparse
import json
from pathlib import Path
import torch
from kv_natural_prefix_address import rows, model, LET, IDS
from kv_natural_prefix_optin import open_read, next_probs


def main(a):
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    a.smoke=False
    data=rows(a)
    m=model(a)
    head,profile=open_read(a.readout)
    saved=json.loads(a.result.read_text())
    assert profile["seed"]==saved["seed"]==1501
    metrics=saved["capped"]
    cnt=0; err=0.
    for book in ("alice","oz"):
        for tag in ("correct","wrong","ambiguous","absent","survey"):
            panel=f"{book}_{tag}"
            for i in (0,len(data[panel])//2,len(data[panel])-1):
                row=data[panel][i]
                prob,diag=next_probs(m,head,row[1],threshold=0.,support=0.,alpha=.009)
                y=IDS[LET.index(row[2][0])]
                got=float(-prob[y].log())
                err=max(err,abs(got-metrics[panel]["nll_rows"][i]))
                assert abs(got-metrics[panel]["nll_rows"][i])<1e-5
                assert diag["applied"]==metrics[panel]["active_rows"][i]
                if not diag["applied"]:
                    assert torch.equal(prob,diag["base"])
                assert torch.all(prob >= .991*diag["base"]-1e-7)
                cnt+=1
    print(json.dumps(dict(executed_rows=cnt,max_first_nll_error=err,checkpoint_seed=1501,alpha=.009),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("alice","oz","base","readout","result"):p.add_argument(k,type=Path)
    main(p.parse_args())
