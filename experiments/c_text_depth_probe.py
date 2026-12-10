"""Paired inference-depth diagnostic on a single step-20 Loop-trained checkpoint."""
from pathlib import Path
import argparse, hashlib, json
import torch
from c_text_corpus_scale import BASE, CONTEXT, TextC, codec, dataset, digest

def metrics(z):
    correct=z[:,:,0].bool()
    true_logp=z[:,:,1]; top_logp=z[:,:,2]
    out={}
    for a,b in [(0,1),(0,2),(1,2)]:
        c,d=correct[a],correct[b]
        wrong=~c & ~d
        out[f'{a}_to_{b}']=dict(
          right_to_wrong=int((c & ~d).sum()), wrong_to_right=int((~c & d).sum()),
          wrong_both=int(wrong.sum()),
          wrong_both_true_logp_mean_delta=float((true_logp[b]-true_logp[a])[wrong].mean()),
          wrong_both_top_logp_mean_delta=float((top_logp[b]-top_logp[a])[wrong].mean()))
    return dict(tokens=z.shape[1], top1_correct=correct.sum(1).tolist(),
        mean_nll=(-true_logp.mean(1)).tolist(), transitions=out)

@torch.inference_mode()
def main(ckpath, manifest, data, output):
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with ckpath.open('rb') as f:
        sha=hashlib.file_digest(f,'sha256').hexdigest()
    assert sha==BASE[2]
    ck=torch.load(ckpath,weights_only=True,mmap=True,map_location='cpu')
    assert ck['step']==20 and ck['report']['refinements']==2
    conf=ck['config']
    with torch.device('meta'): model=TextC(conf)
    model.load_state_dict(ck['model'],strict=True,assign=True)
    model.eval()
    m=json.loads(manifest.read_text())
    enc,tok=codec(conf,data/'tokenizer.json'); assert tok==m['tokenizer_sha256']
    out={}
    for n,blocks in m['held'].items():
        (v,),(h,)=dataset([data/f'{n}.txt'],enc)
        assert (h[1],digest(v))==(m['books'][n]['sha256'],m['books'][n]['token_sha256'])
        rows=[[],[],[]]
        for p in blocks:
            x=v[p['offset']:p['offset']+CONTEXT]; assert digest(x)==p['input_sha256']
            x=x.unsqueeze(0); y=x[:,1:]
            for r in range(3):
                l=model(x,refinements=r)[:,1:]
                top,ix=l.max(-1); norm=l.logsumexp(-1)
                obs=l.gather(-1,y[:,:,None]).squeeze(-1)
                rows[r].append(torch.stack(((ix==y).float(),obs-norm,top-norm),-1).flatten(0,1))
        out[n]=torch.stack([torch.cat(row) for row in rows])
        print(n,flush=True)
    doc=dict(checkpoint_sha256=sha, step=20, depths=[0,1,2], by_book={n:metrics(r) for n,r in out.items()},
             pooled=metrics(torch.cat(list(out.values()),dim=1)))
    partial=output.with_suffix(output.suffix+'.partial')
    partial.write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
    partial.replace(output)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','manifest','data','out'):
        p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    main(a.checkpoint,a.manifest,a.data,a.out)
