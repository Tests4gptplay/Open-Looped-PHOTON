"""Analytic and meta-storage sizing for the text-only C target, not a trained model."""
import argparse
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def shapes(c):
    h=c['hidden_size']; f=c['intermediate_size']; q=c['attention_heads']*c['head_dim']
    k=c['kv_heads']*c['head_dim']; d=c['head_dim']; vocab=c['vocab_size']
    assert c['scope']=='text_only' and c['loop_reuses_stage_weights'] and c['tied_token_embedding_and_output']
    assert c['attention_heads']%c['kv_heads']==0 and c['head_dim']>0
    g1,g2=c['chunk_factors']
    # GQA projections and RMSNorm scales; no attention/FFN biases.
    block=[(q,h),(k,h),(k,h),(h,q),(f,h),(f,h),(h,f),(h,),(h,),(d,),(d,)]
    stages={s:block*n for s,n in c['layer_stages'].items()}
    return {'shared_embedding_and_logits':[(vocab,h)],**stages,
            'two_chunkers_and_two_converters':[(h,g1*h),(h,g2*h),(g1*h,h),(g2*h,h)],
            'final_norm':[(h,)]}


def sizing(c,verify):
    import math
    layout=shapes(c)
    counts={k:sum(math.prod(shape) for shape in params) for k,params in layout.items()}
    total=sum(counts.values())
    assert total==c['expected_unique_parameters']
    if verify:
        # No storage or forward. Confirm unique tensor geometry and shared output embedding.
        import torch
        from torch import nn
        book=nn.ParameterDict({k:nn.ParameterList([nn.Parameter(torch.empty(s,device='meta')) for s in v])
                               for k,v in layout.items()})
        book['shared_output_alias']=book['shared_embedding_and_logits'][0]
        actual=sum(p.numel() for p in book.parameters())
        assert actual==total
    layers=c['layer_stages']['enc2']
    # Planning-only: persistent buffer is assumed only in enc2, one item/group; scratch not counted.
    factor=math.prod(c['chunk_factors'])
    bf16_kv_bytes=layers*2*c['kv_heads']*c['head_dim']*2
    return dict(status=c['status'],unique_parameters=total,params_by_part=counts,
        bf16_parameter_bytes=2*total,example_adamw_parameter_state_bytes=16*total,
        plan_enc2_bf16_kv_bytes_per_committed_group=bf16_kv_bytes,
        plan_enc2_bf16_kv_bytes_per_input_token=bf16_kv_bytes/factor,
        meta_verified=verify,actual_model_training=False)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--config',type=Path,default=ROOT/'configs/c_text_0p6b_geometry.json')
    p.add_argument('--meta-verify',action='store_true')
    a=p.parse_args()
    print(json.dumps(sizing(json.loads(a.config.read_text()),a.meta_verify),indent=2,allow_nan=False))
