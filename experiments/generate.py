"""Run a published Open Looped-PHOTON character checkpoint on CPU."""
import argparse
import unicodedata

import torch

from looped_photon_v08_boundary_bridge import BoundaryBridge, LoopedPhotonLM


def normal(text, alphabet):
    text=unicodedata.normalize("NFKC",text).lower()
    text=text.translate(str.maketrans({"’":"'","‘":"'","“":'"',"”":'"',"—":"-","–":"-"}))
    return "".join(c if c in alphabet else " " for c in text)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("prompt")
    p.add_argument("--characters",type=int,default=48)
    p.add_argument("--seed",type=int,default=583811)
    p.add_argument("--greedy",action="store_true")
    p.add_argument("--recgen-write",choices=("native","accepted-blend"),default="native",
                   help="opt-in B-only accepted-block re-encoding; native is unchanged")
    p.add_argument("--recgen-reader",help="opt-in certified Top-2 reader matched to this checkpoint")
    args=p.parse_args()
    if args.recgen_reader and args.recgen_write!="accepted-blend":
        p.error("--recgen-reader requires --recgen-write accepted-blend")
    if not 1 <= args.characters <= 256:
        p.error("--characters must be within 1–256")
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    info=torch.load(args.checkpoint,weights_only=True,map_location="cpu")
    cls={"A":LoopedPhotonLM,"B":BoundaryBridge}[info["arm"]]
    alphabet=info["alphabet"]
    text=normal(args.prompt,alphabet)
    if not text.strip():
        p.error("provide a nonempty prompt")
    ids=torch.tensor([[alphabet.index(c) for c in text]],dtype=torch.long)
    if args.recgen_write=="accepted-blend":
        if info["arm"]!="B":
            p.error("--recgen-write accepted-blend requires a B checkpoint")
        if args.recgen_reader:
            from kv_targeted_top2 import TargetedBridge
            model=TargetedBridge(**info["config"]).eval()
        else:
            from recgen_commit_write import CommitWriteBridge
            model=CommitWriteBridge(policy="blend",**info["config"]).eval()
    else:
        model=cls(**info["config"]).eval()
    model.load_state_dict(info["state_dict"],strict=True)
    if args.recgen_reader:
        from kv_certified_top2 import CertifiedTop2
        from kv_targeted_top2 import weight_sha
        saved=torch.load(args.recgen_reader,weights_only=True,map_location="cpu")
        if saved.get("mode")!="certified-top2-v2":
            p.error("--recgen-reader requires a certified-top2-v2 reader")
        if saved.get("base_sha256")!=weight_sha(args.checkpoint):
            p.error("reader was trained for a different base checkpoint")
        dims=(model.core.d0,model.core.d2,4*model.core.d0)
        if tuple(saved.get(k) for k in ("hidden","width","observation"))!=dims:
            p.error("reader dimensions do not match this checkpoint")
        model.targeted=CertifiedTop2(*dims).eval()
        model.targeted.load_state_dict(saved["state_dict"],strict=True)
    generator=torch.Generator().manual_seed(args.seed)
    result=[]
    with torch.no_grad():
        state=model.prefill(ids)
        for _ in range(args.characters):
            prediction=model.predict(state)
            if args.greedy:
                token=prediction.logits[:,0].argmax(-1,keepdim=True)
            else:
                v,i=prediction.logits[:,0].topk(min(6,len(alphabet)),dim=-1)
                token=i.gather(-1,torch.multinomial((v/.85).softmax(-1),1,generator=generator))
            state=model.accept(state,prediction,token)
            result.append(alphabet[int(token[0,0])])
    print(text+"".join(result))


if __name__=="__main__":
    main()
