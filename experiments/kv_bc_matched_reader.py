"""Controlled B/C reader: visible query, committed KV, learned routing and free decoding."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F

from kv_bc_autonomous_curriculum import (
    BASE_FILE, COL, DOT, KEY, SEEDS, SPACE, STEPS as PARENT_STEPS,
    VOCAB, carrier_rows, digest, fixtures, load_arm, read, encode, windows,
)

ARCHIVE = Path(__file__).resolve().parents[1] / 'checkpoints' / 'bc-autonomous'
PARENT_SHA = {
    'B-8441':'9a6093c2719808a8d49bc18484395002969de29592bfc4fcc0d44c51d16a7525',
    'B-8461':'8345e94556be5dbca55cf6a2494145871c91497408f1ef7f2765cd7d52952d4c',
    'B-8489':'9e8bebbf4c5c55fda9a21480f43775c93b196cad080e2f749f71c66c5327663f',
    'C-8441':'3a2c5edde2c0a5a70e516496a3dab24ff67703a75bc19e1b6fb5cfc339a3b3f2',
    'C-8461':'33aaaf00832a1a7dd1c7ae28afb13d827341a407f7a1f8cc24228cd1e86f683d',
    'C-8489':'6664ffb08a072b4814e01d82da22cb9767d45026007bc33c2fff701997909cdf',
}
WIDTHS = (32, 40, 48)
IDS = (36, 1400, 103)
STEPS = 1100
BATCH = 64
TRAIN_SIZE = 512
HELD_SIZE = 128


def pack(t):
    return bytes(t.to(torch.uint8).flatten().tolist())


def observed_key(frame):
    """Only the visible query symbol is supplied to the learned reader."""
    return (frame[:, -2:-1] == KEY).long().argmax(1)


def annotate(frame):
    """Raw text is used for labels/metrics only, outside reader inference."""
    n, w = frame.shape
    mask = (frame[:, :-4, None] == KEY).any(2)
    assert mask.sum(1).eq(2).all()
    pos = torch.where(mask)[1].reshape(n, 2)
    at = pos - 1
    tags = (frame.gather(1, pos)[:,:,None] == KEY).long().argmax(2)
    val = frame[torch.arange(n)[:,None,None], at[:,:,None] + COL]
    assert (at % 4 == 0).all() and (at[:,1] >= at[:,0]+8).all()
    idx = at // 4
    # Full cache has W/4 slots, and W/4-1 consecutive pairs.
    null = w // 4 - 1
    q = observed_key(frame)
    pmatch = tags == q[:,None]
    j = pmatch.long().argmax(1)
    route = torch.where(pmatch.any(1), idx[torch.arange(n),j], null)
    return idx, tags, val, q, route


@torch.no_grad()
def features(m, frames):
    out=[]
    for x in frames.split(48):
        s = m.prefill(x)
        assert s.commits == x.shape[1]//4 and s.pending.shape[1] == 0
        out.append(torch.cat([t.transpose(1,2).flatten(2) for t in (s.kv.k,s.kv.v)],2))
    x=torch.cat(out)
    assert torch.isfinite(x).all()
    return x


def pair(kv):
    return torch.cat((kv[:,:-1], kv[:,1:]), 2)


class Reader(nn.Module):
    def __init__(self, d, h=48):
        super().__init__()
        self.router = nn.Sequential(nn.LayerNorm(2*d),nn.Linear(2*d,h),nn.GELU(),nn.Linear(h,5))
        self.null_score = nn.Parameter(torch.tensor(-2.))
        self.null = nn.Parameter(torch.zeros(2*d))
        self.seed_state = nn.Sequential(nn.LayerNorm(2*d),nn.Linear(2*d,h),nn.Tanh())
        self.embed = nn.Embedding(len(VOCAB)+1,16)
        self.cell = nn.GRUCell(16,h)
        self.out = nn.Linear(h,len(VOCAB))
        self.boundary = nn.Sequential(nn.LayerNorm(d),nn.Linear(d,h),nn.GELU(),nn.Linear(h,len(VOCAB)))

    def rank(self, cache, q):
        cand = pair(cache)
        tag = self.router(cand)
        logits = tag.log_softmax(2).gather(2,q[:,None,None].expand(-1,cand.shape[1],1)).squeeze(2)
        score = torch.cat((logits,self.null_score.expand(len(q),1)),1)
        return cand, tag, score

    def gathered(self, cand, index):
        ext = torch.cat((cand,self.null[None,None].expand(len(cand),1,-1)),1)
        return ext[torch.arange(len(cand)),index]

    def decode(self, kv, teacher=None):
        h = self.seed_state(kv)
        inp = torch.full((len(kv),),len(VOCAB),dtype=torch.long)
        zs=[]
        for j in range(4):
            h=self.cell(self.embed(inp),h)
            z=self.out(h)
            zs.append(z)
            inp = z.argmax(1) if teacher is None else teacher[:,j]
        return torch.stack(zs,1)

    def forward(self, cache, query):
        cand, _, rank = self.rank(cache,query)
        index = rank.argmax(1)
        return index, self.decode(self.gathered(cand,index)).argmax(2)


def training_pool(m, tr, seed, n):
    train = []
    sha = hashlib.sha256()
    for w in WIDTHS:
        # Two independently sampled, unique raw carriers per side; never include held books.
        x = encode(windows(tr[0],n//2,w,seed+29*w) + windows(tr[1],n//2,w,seed+31*w))
        x, y, mk = fixtures(x,torch.Generator().manual_seed(seed+320143+w),3)
        sha.update(pack(x)+pack(y)+pack(mk))
        idx, tags, value, q, correct = annotate(x)
        train.append((features(m,x),idx,tags,value,q,correct))
    return train, sha.hexdigest()


def fit(net, dataset, seed, smoke, *, max_steps=STEPS, step_check=None):
    g = torch.Generator().manual_seed(seed+500333)
    opt = torch.optim.AdamW(net.parameters(),lr=.002)
    wts = torch.tensor([1.,1.,1.,1.,.2])
    sha = hashlib.sha256()
    trace=[]
    start = time.monotonic()
    steps = 6 if smoke else max_steps
    for j in range(steps):
        z = dataset[j % len(dataset)]
        ix = torch.randint(len(z[0]),(BATCH,),generator=g)
        sha.update(b''.join(i.to_bytes(4,'little') for i in ix.tolist()))
        cache, idx, tags, val, q, correct = [p[ix] for p in z]
        n=len(cache)
        r = torch.arange(n)[:,None]
        cand, tag, score = net.rank(cache,q)
        slot_y = torch.full(tag.shape[:2],4)
        slot_y[r,idx] = tags
        slot = F.cross_entropy(tag.flatten(0,1),slot_y.flatten(),weight=wts)
        select = F.cross_entropy(score,correct)
        known = cand[r,idx].flatten(0,1)
        full = torch.cat((val.flatten(0,1),torch.full((2*n,1),DOT)),1)
        value = F.cross_entropy(net.decode(known,full).flatten(0,1),full.flatten())
        absence = F.cross_entropy(net.decode(net.null[None])[:,0],torch.tensor([DOT]))
        first = F.cross_entropy(net.boundary(cache[r,idx].flatten(0,1)),full[:,0])
        loss = slot+select+value+.1*absence+.5*first
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True)
        opt.step()
        if step_check is not None:
            step_check(j+1,net)
        if j==0 or (j+1)%100==0 or j+1==steps:
            trace.append([j+1, *[float(x.detach()) for x in (slot,select,value,absence,first)]])
            print(trace[-1],file=sys.stderr,flush=True)
    return dict(steps=steps,training_seconds=time.monotonic()-start,updates_sha=sha.hexdigest(),loss=trace)


@torch.no_grad()
def scan(net, cache, query):
    # Critical separation: evaluate the predicted path before supplying labels.
    notes=[]
    for k,q in zip(cache.split(128),query.split(128),strict=True):
        ix,out = net(k,q)
        row = torch.arange(len(k))
        # For a null selection the diagnostic displays a placeholder; never count it correct.
        one = net.boundary(k[row,ix]).argmax(1)
        notes.append((ix,out,one))
    return [torch.cat(a) for a in zip(*notes,strict=True)]


@torch.no_grad()
def evaluate(m, net, book, ident, train_texts, count, w):
    raw = carrier_rows(book,count,w,831889+37*ident+w,train_texts)
    xs, ys, near, hard = fixtures(raw,torch.Generator().manual_seed(191479+11*ident+w),3,True)
    all_x=torch.cat(xs)
    cache = features(m,all_x)
    chosen, generated, picked_first = scan(net,cache,observed_key(all_x))
    idx,tags,val,q,truth = annotate(all_x)
    assert torch.equal(ys[0][:,:3],val[:count][torch.arange(count), (tags[:count]==q[:count,None]).long().argmax(1)])
    row = torch.arange(len(truth))
    right = net.decode(net.gathered(pair(cache),truth)).argmax(2)
    wrong_idx = torch.where(truth == idx[:,0],idx[:,1],idx[:,0])
    wrong = net.decode(net.gathered(pair(cache),wrong_idx)).argmax(2)
    oracle_first = net.boundary(cache[row,truth]).argmax(1)
    pr = generated.split(count); oo = right.split(count); ww = wrong.split(count)
    rr = (chosen==truth).split(count)
    zz = oracle_first.split(count); aa=picked_first.split(count)
    hit = (pr[0]==ys[0]).all(1)
    edits=[hit & (pr[j+1]==ys[j+1]).all(1) for j in range(3)]
    flip=hit & (pr[4]==ys[4]).all(1)
    boundary=(zz[0]==ys[0][:,0]) & (zz[1]==ys[1][:,0])
    one_live=(aa[0]==ys[0][:,0])&(aa[1]==ys[1][:,0])&rr[0]&rr[1]
    # Same observed query and all previous slots. Boundary field alone is changed.
    first_slot=truth[:count]
    delta=cache[row[:count],first_slot]!=cache[row[:count]+count,first_slot]
    if (m.write is False):
        assert not delta.any()
        assert not boundary.any()  # equal single-slot input cannot read both labels correctly
    render=lambda y: [''.join(VOCAB[i] for i in line) for line in y.tolist()]
    return dict(
        fixture_sha=digest(b''.join(pack(t) for t in [*xs,*ys])),
        near=near.tolist(),hard=hard.tolist(),
        expected=[render(y) for y in ys],generated=[render(p) for p in pr],
        routed=[x.tolist() for x in chosen.split(count)], true_slots=[x.tolist() for x in truth.split(count)],
        exact=hit.tolist(), field_pairs=[z.tolist() for z in edits], key_flip=flip.tolist(),
        joint=torch.stack([*edits,flip]).all(0).tolist(),
        oracle_joint=torch.stack([(t==y).all(1) for t,y in zip(oo[:5],ys,strict=True)]).all(0).tolist(),
        oracle_exact=(oo[0]==ys[0]).all(1).tolist(), wrong_exact=(ww[0]==ys[0]).all(1).tolist(),
        route=rr[0].tolist(), absent_route=rr[6].tolist(),
        absent_stop=(pr[6][:,0]==DOT).tolist(), decoy_unchanged=(pr[0]==pr[5]).all(1).tolist(),
        first_slot_changed=delta.any(1).tolist(), boundary_pair_oracle=boundary.tolist(), boundary_pair_routed=one_live.tolist())


def backbone(arm,seed):
    name=f'{arm}-{seed}'
    path=ARCHIVE/(name+'.pt')
    sha=digest(path.read_bytes())
    assert sha==PARENT_SHA[name]
    ck=torch.load(path,map_location='cpu',weights_only=True)
    assert ck['base_sha']==digest(BASE_FILE.read_bytes()) and ck['steps']==PARENT_STEPS
    assert (ck['arm'],ck['seed'])==(arm,seed)
    m=load_arm(arm)
    m.load_state_dict(ck['state_dict'],strict=True)
    assert m.depth==2 and m.reader is None
    return m, sha


@torch.no_grad()
def same_weights_write_toggle(m, book, tr, n):
    other = load_arm('B')
    other.load_state_dict(m.state_dict(),strict=True)
    assert state_sha(m)==state_sha(other)
    raw = carrier_rows(book,n,40,831889+37*36+40,tr)
    xs, _, _, _ = fixtures(raw,torch.Generator().manual_seed(191479+11*36+40),3,True)
    r = torch.arange(n)
    address = annotate(xs[0])[-1]
    out={}
    for name, arm in (('B',other),('C',m)):
        x,y=(features(arm,z) for z in xs[:2])
        changed = (x[r,address]!=y[r,address]).any(1)
        earlier = torch.arange(x.shape[1])[None,:] < address[:,None]
        assert torch.equal(x[earlier],y[earlier])
        out[name] = int(changed.sum())
    assert out['B']==0
    return dict(count=n,changed_first_slot=out,earlier_slots_same=True,
                same_weights=True,weight_source='C-8441')


def state_sha(model):
    out=hashlib.sha256()
    for k,t in model.state_dict().items():
        out.update(k.encode())
        out.update(bytes(t.contiguous().reshape(-1).view(torch.uint8).tolist()))
    return out.hexdigest()


def main(a):
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.use_deterministic_algorithms(True)
    train_texts=[read(a.data,i) for i in (11,174)]
    m,parent=backbone(a.arm,a.seed)
    frozen=state_sha(m)
    assert not any(p.requires_grad for p in m.parameters())
    single=features(m,encode([' a a a a a a a a a a a a']))[0]
    torch.manual_seed(a.seed+85523)
    net=Reader(single.shape[-1])
    init=state_sha(net)
    if a.replay:
        ck=torch.load(a.replay,map_location='cpu',weights_only=True)
        assert (ck['parent_sha'],ck['seed'],ck['arm'])==(parent,a.seed,a.arm)
        net.load_state_dict(ck['reader'],strict=True)
        tr=None
    else:
        pools, dataset_sha=training_pool(m,train_texts,a.seed,8 if a.smoke else TRAIN_SIZE)
        tr=fit(net,pools,a.seed,a.smoke)|dict(ordered_dataset_sha=dataset_sha)
    if a.save:
        assert not a.replay and not a.smoke
        torch.save(dict(parent_sha=parent,arm=a.arm,seed=a.seed,reader=net.state_dict()),a.save)
    net.eval()
    result={}
    for i in ((IDS[0],) if a.smoke else IDS):
        book=read(a.data,i)
        result[i]={w:evaluate(m,net,book,i,train_texts,8 if a.smoke else HELD_SIZE,w) for w in (40,64)}
    audit = same_weights_write_toggle(m,read(a.data,36),train_texts,8 if a.smoke else HELD_SIZE) if (a.arm,a.seed)==('C',8441) else None
    assert state_sha(m)==frozen
    print(json.dumps(dict(arm=a.arm,seed=a.seed,reader_params=sum(p.numel() for p in net.parameters()),
        parent_sha=parent,reader_init_sha=init,frozen=True,training=tr,results=result,torch=str(torch.__version__),
        smoke=a.smoke,same_weights_write_toggle=audit),allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('--arm',choices=('B','C'),required=True)
    p.add_argument('--seed',choices=SEEDS,type=int,default=8441)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--replay',type=Path)
    p.add_argument('--save',type=Path)
    main(p.parse_args())
