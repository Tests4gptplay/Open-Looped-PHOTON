"""Sequential, warmed timing and reload parity for the paired trained seeds."""
import argparse,json,time
from statistics import median
from pathlib import Path
import torch
from kv_anchor_suffix_tune import novel
from kv_native_stream_readout import windows,encode
from kv_bc_fixed_loop_continuation import prose,invariants
from looped_photon_v08_c import load_arm,BASE_SHA

def main(a):
    torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    t=novel(a.war,"8417469e3ab664749f7b36ebb85799075818207b0380b54c27d07d592a44117d")
    m={}
    for k,p in (("B",a.b),("C",a.c)):
        ck=torch.load(p,weights_only=True,map_location="cpu")
        assert ck["format"]=="bc-matched-continuation-v1" and ck["arm"]==k and ck["seed"]==7407
        assert ck["base_sha"]==BASE_SHA and ck["depth"]==2
        n=load_arm(k).eval();n.load_state_dict(ck["state_dict"],strict=True)
        assert all(invariants(n,t).values())
        r=json.loads((a.metrics/f"{k}-7407.json").read_text())["held"]["war"]["prose"]["loss_rows"]
        exact=prose(n,t,160,723831)["loss_rows"]
        assert r==exact
        m[k]=n
    x=encode(windows(t,8,64,618251))
    for n in m.values():n.generate(x,8)
    durations={"B":[],"C":[]}
    for j in range(6):
        for k in (("B","C") if j%2==0 else ("C","B")):
            tick=time.monotonic();m[k].generate(x,8)
            durations[k].append((time.monotonic()-tick)*1000/(8*8))
    print(json.dumps(dict(reload_exact=True,round_order="alternating B/C",
        units="ms per generated char including real prompt prefill; batch 8; one CPU thread",
        median={k:median(t) for k,t in durations.items()},measurements=durations),indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("b","c","war","metrics"):p.add_argument(k,type=Path)
    main(p.parse_args())
