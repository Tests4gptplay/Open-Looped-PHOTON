"""Open Looped-PHOTON: locked external-book replication and transfer probe."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import torch
import looped_photon_v08_boundary_bridge as ab
from looped_photon_v08_boundary_bridge import BoundaryBridge, LoopedPhotonLM, score_positions
from looped_photon_v07_char_lm import VOCAB, baseline, corpus as alice, encode, eval_model, samples, windows

SOURCE="https://www.gutenberg.org/cache/epub/55/pg55.txt"
DIGEST="969bffab7740d4d8a0bac332d78bd0152ad4a40a2efc52f06c74a9bb6120be75"


def oz(path):
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=DIGEST:
        raise ValueError("unexpected Oz edition digest")
    text=raw.decode("utf-8-sig").replace("\r\n","\n")
    marks=list(re.finditer(r"^Chapter ([IVX]+)[ \t]*$",text,re.M))
    assert len(marks)==24 and [marks[i][1] for i in (0,18,20,23)]==["I","XIX","XXI","XXIV"]
    end=text.index("*** END OF",marks[-1].end())
    def normalize(x):
        x=unicodedata.normalize("NFKC",x).lower().translate(str.maketrans({"’":"'","‘":"'","“":'"',"”":'"',"—":"-","–":"-","…":"..."}))
        return re.sub(r" +"," ","".join(c if c in VOCAB else " " for c in x)).strip()
    return normalize(text[marks[0].end():marks[18].start()]),normalize(text[marks[20].end():end])


@torch.no_grad()
def transfer(oz_path,alice_path,a_path,b_path):
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    train,held=oz(oz_path)
    a_train,_=alice(alice_path)
    rows=windows(held,256,21,551,exclude=train)
    assert not any(r in a_train for r in rows)
    t=encode(rows)
    models=[]
    for name,p,cls in (("A",a_path,LoopedPhotonLM),("B",b_path,BoundaryBridge)):
        d=torch.load(p,weights_only=True,map_location="cpu")
        assert d["arm"]==name and d["seed"]==7407 and d["alphabet"]==VOCAB
        m=cls(**d["config"]).eval()
        m.load_state_dict(d["state_dict"],strict=True)
        models.append(dict(arm=name,trained_on="Alice I–X only",score=eval_model(m,t,13),
                           phases=score_positions(m,t,13),samples=samples(m,rows,13),
                           checkpoint_sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    print(json.dumps(dict(source=SOURCE,source_sha256=DIGEST,train_chr=len(train),test_chr=len(held),
                          train_chapters="I–XVIII",unused="XIX–XX",test_chapters="XXI–XXIV",
                          windows=len(rows),positions=t.shape[0]*8,zero_shot=models,
                          alice_ngram=baseline(encode([a_train])[0],t,13),
                          oz_ngram=baseline(encode([train])[0],t,13)),indent=2,ensure_ascii=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("text",type=Path)
    p.add_argument("--arm",choices=("A","B"))
    p.add_argument("--seed",type=int,default=7407)
    p.add_argument("--steps",type=int,default=400)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--transfer",nargs=3,type=Path,metavar=("ALICE_TEXT","ALICE_A","ALICE_B"))
    a=p.parse_args()
    if bool(a.arm)==bool(a.transfer):
        p.error("pick one --arm or --transfer")
    if a.transfer:
        transfer(a.text,*a.transfer)
    else:
        # Local-process dataset injection; reuse the exact A/B optimizer,
        # schedule, metric code and training/streaming assertions.
        ab.corpus=oz
        ab.run(a.text,a.arm,a.seed,a.steps,a.checkpoint)
