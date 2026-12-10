"""Blind transfer of the published fixed mixture to Gutenberg 1342/113."""
import argparse, hashlib, json, re
from pathlib import Path
from types import SimpleNamespace
import torch
from generate import normal
from kv_native_stream_readout import VOCAB
from kv_natural_prefix_address import collect, capture, model, held_test
from kv_natural_prefix_optin import open_read

HEAD_SHA = "ad30d8b84dc4bc0512cbf659dd7c752f3dc53381547a2d8dd2f2e8b736d4b9c3"

def main(a):
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    assert hashlib.sha256(a.head.read_bytes()).hexdigest()==HEAD_SHA
    head,profile=open_read(a.head)
    assert profile["seed"]==1501
    writer=model(SimpleNamespace(base=a.base))
    out=dict(head_sha256=HEAD_SHA,base_sha256=hashlib.sha256(a.base.read_bytes()).hexdigest(),
             alpha=.009,confidence_floor=0,support_floor=0,torch_version=str(torch.__version__),books={})
    for id_,seed,file,expected in ((1342,696271,a.pride,a.pride_sha),(113,696273,a.garden,a.garden_sha)):
        raw=file.read_bytes()
        digest=hashlib.sha256(raw).hexdigest();assert digest==expected
        txt=raw.decode("utf-8-sig")
        marks=list(re.finditer(r"(?im)^\*\*\*[ \t]*(START|END) OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\*\*\*[ \t]*\r?$",txt))
        assert len(marks)>=2 and marks[0][1].upper()=="START" and marks[-1][1].upper()=="END"
        rr=collect(normal(txt[marks[0].end():marks[-1].start()],VOCAB),seed)
        panels=dict(survey=rr[:256])
        for tag in ("correct","wrong","ambiguous","absent"):panels[tag]=[r for r in rr if r[-1]==tag][:144]
        assert len(panels["survey"])==256 and min(map(len,panels.values()))>=24
        uniq={r[1]:r for ls in panels.values() for r in ls};uu=list(uniq.values())
        f=capture(writer,uu);ij={r[1]:i for i,r in enumerate(uu)}
        pack={}
        for k,ls in panels.items():
            fx=tuple(x[[ij[r[1]] for r in ls]] for x in f)
            t=held_test(head,fx,ls,0,0,.009)
            t.update(rows=len(ls),row_word_offsets=[r[0] for r in ls],
                worst_harm=max(n-o for o,n in zip(t["off_rows"],t["nll_rows"],strict=True)))
            for o,n,active in zip(t["off_rows"],t["nll_rows"],t["active_rows"],strict=True):
                if not active:assert o==n
                assert n-o<.00905
            pack[k]=t
        c=pack["correct"];exact=c["full_suffix_exact_source_foil_zero"]
        gates=dict(positive=c["gain"]>=.02 and c["act"]>=.10,wrong=pack["wrong"]["gain"]>=-.01,
                   survey=pack["survey"]["gain"]>=-.01,
                   absent_ambiguous=all(pack[k]["act"]==0 and pack[k]["gain"]==0 for k in ("absent","ambiguous")),
                   suffix=exact[0]>max(exact[1:]))
        out["books"][str(id_)]=dict(seed=seed,source_url=f"https://www.gutenberg.org/cache/epub/{id_}/pg{id_}.txt",
            raw_sha256=digest,candidates=len(rr),panels=pack,gates=gates,passes=all(gates.values()))
        print(id_,gates,{k:(v["rows"],v["gain"],v["act"]) for k,v in pack.items()},"exact",exact,flush=True)
    a.output.write_text(json.dumps(out,separators=(",",":"),allow_nan=False)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for s in ("base","head","pride","garden","output"):p.add_argument(s,type=Path)
    p.add_argument("--pride-sha",required=True);p.add_argument("--garden-sha",required=True)
    main(p.parse_args())
