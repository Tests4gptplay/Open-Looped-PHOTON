"""Trainable text C: grouped causal hierarchy and an immutable coarse streaming cache."""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        h, f, d = (c[x] for x in ('hidden_size','intermediate_size','head_dim'))
        self.nq,self.nk,self.d=c['attention_heads'],c['kv_heads'],d
        assert self.nq%self.nk==0 and d%2==0
        self.q=nn.Linear(h,self.nq*d,bias=False); self.k=nn.Linear(h,self.nk*d,bias=False)
        self.v=nn.Linear(h,self.nk*d,bias=False); self.o=nn.Linear(self.nq*d,h,bias=False)
        self.qn=nn.RMSNorm(d,eps=1e-6); self.kn=nn.RMSNorm(d,eps=1e-6)
        self.an=nn.RMSNorm(h,eps=1e-6); self.fn=nn.RMSNorm(h,eps=1e-6)
        self.g=nn.Linear(h,f,bias=False); self.u=nn.Linear(h,f,bias=False); self.down=nn.Linear(f,h,bias=False)

    def rotary(self,x,pos):
        z=torch.arange(0,self.d,2,device=x.device,dtype=torch.float32)/self.d
        angles=pos.float()[:,None]*(1_000_000.**(-z))[None,:]
        co,si=angles.cos()[None,None].to(x.dtype),angles.sin()[None,None].to(x.dtype)
        a,b=x[...,0::2],x[...,1::2]
        return torch.stack((a*co-b*si,b*co+a*si),-1).flatten(-2)

    def forward(self,x,past=None):
        b,n,_=x.shape
        qkv=self.an(x)
        def heads(p,k):return p(qkv).reshape(b,n,k,self.d).transpose(1,2)
        q=self.qn(heads(self.q,self.nq));k=self.kn(heads(self.k,self.nk));v=heads(self.v,self.nk)
        old=0 if past is None else past[0].size(2)
        pos=torch.arange(old,old+n,device=x.device)
        q=self.rotary(q,pos); k=self.rotary(k,pos)
        if past is not None:
            k=torch.cat((past[0],k),2);v=torch.cat((past[1],v),2)
        dk=k.repeat_interleave(self.nq//self.nk,dim=1)
        dv=v.repeat_interleave(self.nq//self.nk,dim=1)
        mask=None if past is None or n==1 else torch.arange(old+n,device=x.device)[None,:]<=pos[:,None]
        a=F.scaled_dot_product_attention(q,dk,dv,attn_mask=mask,is_causal=past is None and n>1)
        x=x+self.o(a.transpose(1,2).reshape(b,n,-1))
        z=self.fn(x)
        return x+self.down(F.silu(self.g(z))*self.u(z)),(k,v)


@dataclass(frozen=True)
class Stream:
    caches: tuple
    top: torch.Tensor
    pending: torch.Tensor
    last: torch.Tensor
    committed_groups: int


class TextC(nn.Module):
    """Loosely homologous new token model; not weight-compatible with character v0.8-C."""
    def __init__(self,c):
        super().__init__()
        self.cfg=dict(c); self.h=c['hidden_size']; self.vocab=c['vocab_size']
        self.bos=c.get('bos_token_id',151643 if self.vocab==151936 else self.vocab-1)
        assert 0<=self.bos<self.vocab and c['chunk_factors']==[2,2]
        assert c.get('tied_token_embedding_and_output',True)
        self.blend=c.get('accepted_blend',.5)
        self.emb=nn.Embedding(self.vocab,self.h)
        self.stages=nn.ModuleDict({k:nn.ModuleList([Block(c) for _ in range(c['layer_stages'][k])])
                                   for k in ('enc1','enc2','dec2','dec1')})
        self.chunk1=nn.Linear(2*self.h,self.h,bias=False)
        self.chunk2=nn.Linear(2*self.h,self.h,bias=False)
        self.convert2=nn.Linear(self.h,2*self.h,bias=False)
        self.convert1=nn.Linear(self.h,2*self.h,bias=False)
        self.final=nn.RMSNorm(self.h,eps=1e-6)
        for mod in self.modules():
            if isinstance(mod,(nn.Linear,nn.Embedding)):
                nn.init.normal_(mod.weight,mean=0.,std=.02)

    def local(self,name,x):
        for layer in self.stages[name]:
            x,_=layer(x)
        return x

    def pairs(self,g):
        # g: [batch,groups,4,h]. Each F1 attention sees just one pair.
        shp=g.shape
        hid=self.local('enc1',g.reshape(-1,2,self.h)).reshape(shp)
        return self.chunk1(hid.reshape(shp[0],shp[1],2,2*self.h))

    def writer(self,g,observed=None):
        b,n,_,_=g.shape
        if observed is None:
            observed=self.pairs(g)
        # Provisional local proposal is formed before the last token is accepted.
        for_proposal=torch.cat((g[:,:,:3],torch.zeros_like(g[:,:,:1])),2)
        prior=self.local('dec2',self.pairs(for_proposal).reshape(-1,2,self.h)).reshape(b,n,2,self.h)
        return self.chunk2((self.blend*observed+(1.-self.blend)*prior).flatten(2))

    def coarse(self,x,previous=None):
        nxt=[]
        if previous is None:previous=(None,)*len(self.stages['enc2'])
        for a,p in zip(self.stages['enc2'],previous,strict=True):
            x,v=a(x,p);nxt.append(v)
        return x,tuple(nxt)

    def decode(self,coarse,seen_pair,shift,refinements):
        b,n,_=coarse.shape
        if refinements<0 or not isinstance(refinements,int):
            raise ValueError('refinements must be a nonnegative integer')
        scaffold=self.convert2(coarse).reshape(b,n,2,self.h)
        # Current pair 0 has no observed pair yet, pair 1 may use only pair 0.
        scaffold=scaffold+torch.stack((torch.zeros_like(seen_pair[:,:,0]),seen_pair[:,:,0]),2)
        pair=self.local('dec2',scaffold.reshape(-1,2,self.h)).reshape(b,n,2,self.h)
        for r in range(refinements+1):
            fine=self.convert1(pair).reshape(b,n,4,self.h)+shift
            hid=self.local('dec1',fine.reshape(-1,2,self.h)).reshape(b,n,4,self.h)
            if r<refinements:
                # Only the earlier hidden position can feed back into this pair.
                # Using the second hidden here would leak the first answer token.
                first=hid[:,:,::2]
                feedback=self.chunk1(torch.cat((first,torch.zeros_like(first)),3))
                pair=self.local('dec2',(scaffold+.25*pair+.125*feedback).reshape(-1,2,self.h)).reshape(b,n,2,self.h)
        return hid

    def forward(self,ids,refinements=2):
        b,t=ids.shape
        if t==0:raise ValueError('empty target sequence')
        x=F.pad(ids,(0,(-t)%4),value=self.bos)
        g=self.emb(x).reshape(b,-1,4,self.h)
        pair=self.pairs(g)
        coarse,_=self.coarse(self.writer(g,pair))
        coarse=torch.cat((torch.zeros_like(coarse[:,:1]),coarse[:,:-1]),1)
        p=torch.cat((x.new_full((b,1),self.bos),x[:,:-1]),1)
        y=self.decode(coarse,pair,self.emb(p).reshape(b,-1,4,self.h),refinements)
        return F.linear(self.final(y.reshape(b,-1,self.h)[:,:t]),self.emb.weight)

    def empty(self,b,device):
        x=torch.empty((b,0),device=device,dtype=torch.long)
        v=self.emb.weight.new_zeros(b,1,self.h)
        return Stream((),v,x,x.new_full((b,1),self.bos),0)

    def prefill(self,prompt_ids):
        b,t=prompt_ids.shape; g=t//4; s=self.empty(b,prompt_ids.device)
        if g:
            obs=self.emb(prompt_ids[:,:4*g]).reshape(b,g,4,self.h)
            top,caches=self.coarse(self.writer(obs))
            top=top[:,-1:].clone()
        else:top,caches=s.top,s.caches
        return Stream(caches,top,prompt_ids[:,4*g:].clone(),prompt_ids[:,4*g-1:4*g].clone() if g else s.last,g)

    def predict(self,state,refinements=2):
        b,k=state.pending.shape
        ids=F.pad(state.pending,(0,4-k),value=self.bos)
        # Last stores the token preceding the group, even when a partial group is pending.
        shift=torch.cat((state.last,ids[:,:-1]),1)
        g=self.emb(ids)[:,None]
        h=self.decode(state.top,self.pairs(g),self.emb(shift)[:,None],refinements)
        return F.linear(self.final(h[:,0,k]),self.emb.weight)

    def accept(self,state,token):
        assert token.ndim==2 and token.shape==(len(state.pending),1)
        ids=torch.cat((state.pending,token),1)
        if ids.shape[1]<4:
            return Stream(state.caches,state.top,ids,state.last,state.committed_groups)
        big=self.writer(self.emb(ids)[:,None])
        z,past=self.coarse(big,state.caches or None)
        return Stream(past,z,ids[:,:0].clone(),token.clone(),state.committed_groups+1)

    def cache_stats(self,state):
        byte=lambda t:t.numel()*t.element_size()
        return dict(kv_bytes=sum(byte(x) for l in state.caches for x in l),
            other_stream_tensor_bytes=sum(byte(x) for x in (state.top,state.pending,state.last)),
            committed_groups=state.committed_groups)
