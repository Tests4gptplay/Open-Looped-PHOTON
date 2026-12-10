"""Post-hoc isolation: change only the decoded query key on paraphrased prompts."""
import argparse
import json
from pathlib import Path

import torch

import kv_targeted_top2 as r
from kv_certified_top2 import CertifiedTop2
from kv_top2_transfer import lambada


@torch.no_grad()
def main(a):
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    base=torch.load(a.base,map_location="cpu",weights_only=True)
    saved=torch.load(a.reader,map_location="cpu",weights_only=True)
    assert saved["base_sha256"]==r.weight_sha(a.base)
    m=r.TargetedBridge(**base["config"]).eval()
    m.load_state_dict(base["state_dict"],strict=True)
    h=CertifiedTop2(saved["hidden"],saved["width"],saved["observation"]).eval()
    h.load_state_dict(saved["state_dict"],strict=True)
    train,held=(r.base.alice if a.book=="alice" else r.base.oz)(a.text)
    windows=r.corpus_rows(held,128,128,91461,exclude=train)
    take=torch.cat((torch.arange(64),torch.arange(128,192)))
    out={}
    for phase,num in r.PHASES.items():
        x,q,src,y=r.examples(windows,num,290147,True)
        x=x[take];q=q[take];src=src[take];y=r.VAL[y[take]]
        true=(q[:,None]==r.KEYS).long().argmax(1)+1
        out[phase]={}
        for name,form in (("which"," which letter was stored under key {key}? "),
                           ("tell"," tell me the value for entry {key}. ")):
            suffix=r.base.encode([form.format(key=r.base.VOCAB[d]) for d in q])
            xx=torch.cat((x[:,:124],suffix),1)
            answers=[];tags=[];real_queries=[];correct_slots=[];source_only=[];multiples=[]
            for ix in torch.arange(len(xx)).split(32):
                s=m.prefill(xx[ix]);d=m.predict(s)
                f=m.features(s,d)
                hidden,k,v,b,obs=f
                score,qlog,tlog=h.components(*f)
                learned_q=qlog.argmax(1);tag=tlog.argmax(-1)
                # Intervention: only replace the output of the query-identity classifier.
                allow=tag==true[ix,None]
                valid=allow.any(1)
                out0=b.clone()
                if valid.any():
                    ss=score[valid].masked_fill(~allow[valid],-torch.inf)
                    ww,ii=ss.topk(2,dim=1)
                    vv=v[valid].gather(1,ii[:,:,None].expand(-1,-1,v.size(-1)))
                    out0[valid]=h.logit(hidden[valid],(ww.softmax(1)[:,:,None]*h.v(vv)).sum(1),b[valid])
                answers.append(out0.argmax(-1))
                direct=v[torch.arange(len(ix)),src[ix]]
                source_only.append(h.logit(hidden,h.v(direct),b).argmax(-1))
                multiples.append(allow.sum(1)>1)
                tags.append(tag[torch.arange(len(ix)),src[ix]]==true[ix])
                real_queries.append(learned_q)
                correct_slots.append(valid)
            yhat,tag,qq,valid=(torch.cat(tx,0) for tx in (answers,tags,real_queries,correct_slots))
            right=yhat==y
            direct_right=torch.cat(source_only)==y
            f=lambda z:float(z.float().mean())
            out[phase][name]=dict(pairs=64,decoded_query_none=f(qq==0),decoded_query_correct=f(qq==true),
                                  source_tag_correct=f(tag),oracle_query_activated=f(valid),
                                  oracle_query_paired=f(right[:64]&right[64:]),
                                  force_true_slot_paired=f(direct_right[:64]&direct_right[64:]),
                                  multiple_matches=f(torch.cat(multiples)))
    subset,n=lambada(a.lambada)
    overlap=sum(prefix+word in train for _,prefix,word in subset)
    print(json.dumps(dict(book=a.book,questions=out,lambada_exact_window_plus_target_in_training=overlap),indent=2))


if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("book",choices=("alice","oz"))
    for k in ("text","base","reader","lambada"):
        a.add_argument(k,type=Path)
    main(a.parse_args())
