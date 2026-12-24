import numpy as np


def vocabulary():
    names='松竹兰梅柳枫杏梨风雨霜雪河溪山海'
    words='我见到了刚看找到听说别人想问请查一下在哪的是'
    chars='□东南西北'+names+''.join(sorted(set(words)))+'白夜班'
    rows=[shift+'查一下'+a+b+'在哪' for i,a in enumerate(names[:8]) for j,b in enumerate(names[8:]) if (i+j)%4 for shift in ('白班','夜班')]
    raw=np.zeros((96,10),int)
    for row,text in zip(raw,rows,strict=True):row[:len(text)]=[chars.index(ch) for ch in text]
    return raw.reshape(8,12,10)


def distance(z):
    return np.linalg.norm(z-np.eye(4)[z.argmax(-1)],axis=-1)


def remap(x,w,mask):
    out=np.zeros((len(w),32,64),'f')
    for j,m in enumerate(mask):
        if m.any():out[j]=np.linalg.pinv(x[m,64:])@(x[m,:64]@w[j])
    return out


def select(x,b,r,w,tick):
    z=b+x[:,:64]@w@r;dist=distance(z);ordered=np.sort(z,axis=-1)
    def take(s):return np.argsort(s,axis=-1).argsort(axis=-1)<16
    masks=dict(residual=dist<=.001,margin=take(ordered[..., -2]-ordered[..., -1]),random=take(np.random.default_rng(110710).random(dist.shape)),allkeys=np.ones_like(dist,bool))
    out={}
    for k,m in masks.items():
        tick();out[k]=remap(x,w,m)
    second=distance(b+x[:,64:]@out['residual']@r)
    return out,dict(**masks,slow=second<=.001,d1=dist,d2=second)


def indices(q,bank):
    idx={tuple(a):j for j,a in enumerate(bank)};assert len(idx)==96
    return np.array([[idx[tuple(a)] for a in batch] for batch in q])


def assess(ix,y,bank,slow,chosen,actual,prior):
    x,b,r=(bank[k] for k in ('x','b','r'));truth=np.zeros((len(ix),len(x)),bool);truth[np.arange(len(ix))[:,None],ix]=1
    assert truth.sum()==y.size
    selected={k:[int((v&truth).sum()),int((v&~truth).sum())] for k,v in chosen.items() if v.dtype.kind=='b'}
    bounds={k:[float(v[truth].max()),float(v[~truth].min())] for k,v in chosen.items() if k.startswith('d')}
    for k,w in slow.items():
        pred=b[ix]+x[ix,64:]@w@r
        assert np.array_equal(pred.argmax(-1),actual[k].argmax(-1))
    hit={k:(z.argmax(-1)==y).astype(float) for k,z in {**prior,**actual}.items()}
    rng=np.random.default_rng(110711)
    def interval(a,n=16):
        v=a.reshape(n,-1).mean(1);return [float(v.mean()),*np.quantile(v[rng.integers(n,size=(4000,n))].mean(1),[.025,.975]).tolist()]
    main=hit['residual'];loss=interval(hit['teacher']-main);gain=interval(main-hit['initial']);swap=interval(main-hit['swapped'],8)
    good=all(selected[k][0]>=.95*truth.sum() and selected[k][1]<=.01*(~truth).sum() for k in ('residual','slow'))
    return dict(passed=bool(good and main.mean()>=.9 and loss[2]<.05 and min(gain[1],swap[1])>.1),selected=selected,bounds=bounds,counts={k:int(v.sum()) for k,v in hit.items()},loss=loss,gain=gain,swap=swap,shared={k:a.nbytes for k,a in bank.items()},personal=slow['residual'][0].nbytes)
