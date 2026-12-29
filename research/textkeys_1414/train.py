"""Train a character context selector from denotations, without token or role labels."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from reader_1269.train import read,save,digest,SEEDS
from learnupdate_1395.train import worlds

MAIN = 'mixed'
MODES = ('seen',MAIN,'new','shuffle','first','new_shuffle','new_first')
LEX = (('松竹梅兰','风雨云雪','甲乙丙丁'),('槐柏杉榆','潮露霞星','春夏秋冬'))
ROOM = ('去{}馆，不去{}馆','别用{1}馆，改用{0}馆','目的地从{1}馆换成{0}馆')
LAMP = ('看{}灯，忽略{}灯','不用{1}灯，只认{0}灯','以{0}灯为准，{1}灯不作数')
PANS = (('灭时读{}盘','亮时读{}盘','跳过{}盘'),('熄灭取{}盘','发亮取{}盘','排除{}盘'),
        ('没亮就查{}盘','没灭就查{}盘','{}盘不用查'))
PAD = '◇'
POSITIONS = (-6,-5,-4,-3,-2,-1,1,2,3,4)
CARDS = (2,2,3,3)
STARTS = (0,2,4,4)


def distractor(rng,taken):
    return int(rng.choice([i for i in range(4) if i not in taken]))


def render(rng,roles,kind):
    room,lamp,off,on = map(int,roles)
    assert off!=on
    rx,lx,px = LEX[int(kind!='seen')]
    fmt = int(rng.integers(2))
    styles = (fmt,fmt,fmt) if kind=='seen' else ((fmt,1-fmt,int(rng.integers(2))) if kind=='mixed' else (2,2,2))
    place = ROOM[styles[0]].format(rx[room],rx[distractor(rng,{room})])
    light = LAMP[styles[1]].format(lx[lamp],lx[distractor(rng,{lamp})])
    options = (off,on,distractor(rng,{off,on}))
    pans = [s.format(px[v]) for s,v in zip(PANS[styles[2]],options)]
    rng.shuffle(pans)
    intro = [place,light]
    rng.shuffle(intro)
    return '。'.join(intro+['，'.join(pans)])+'。'


def parse(text,lex):
    # The supplied lexicon lists symbol types and indices, never the active roles.
    found = [[(i,letters.index(c)) for i,c in enumerate(text) if c in letters] for letters in lex]
    assert list(map(len,found))==[2,2,3]
    pos,labels = zip(*(z for group in found for z in group))
    masked = list(text)
    for i in pos:
        masked[i] = '□'
    contexts = [[masked[i+j] if 0<=i+j<len(text) else PAD for j in POSITIONS] for i in pos]
    return labels,contexts


def encode(texts,lex,vocab=None):
    data = [parse(q,lex) for q in texts]
    if vocab is None:
        vocab = sorted({c for _,windows in data for chars in windows for c in chars})
    layout = {z:i+1 for i,z in enumerate(vocab)}
    codes = np.array([[[layout.get(c,0) for c in chars] for chars in group] for _,group in data])
    idx = codes+np.arange(len(POSITIONS))*(len(vocab)+1)
    return np.array([v for v,_ in data]),idx,vocab


def attend(idx,w):
    out = []
    for j,(start,n) in enumerate(zip(STARTS,CARDS)):
        a = w[j,idx[:,start:start+n]].sum(-1)
        e = np.exp(a-a.max(1,keepdims=True))
        out.append(e/e.sum(1,keepdims=True))
    return out


def resolve(names,idx,w):
    weights = attend(idx,w)
    return np.stack([names[np.arange(len(names)),s+q.argmax(1)] for q,s in zip(weights,STARTS)],1)


def reference(seed):
    rng = np.random.default_rng(34000000+seed)
    texts,obs,targets = [],[],[]
    for _ in range(4096):
        a,b = rng.integers(4,size=2)
        c,d = rng.permutation(4)[:2]
        x = rng.integers(4,size=(4,8))
        x[:,4:] %= 2
        targets.append(int(x[a,d if x[a,4+b] else c]))
        texts.append(render(rng,(a,b,c,d),'seen'))
        obs.append(x)
    return texts,np.array(obs),np.array(targets)


def likelihood(names,idx,w,obs,truth):
    # The learner knows the switch semantics and visible symbols, but no chosen position.
    q = attend(idx,w)
    i = np.arange(len(idx))[:,None,None]
    values = obs[i,names[:,:2,None],names[:,None,4:]]
    bits = obs[i,names[:,:2,None],4+names[:,None,2:4]]
    hit = (values==truth[:,None,None]).astype(float)
    a,b = [(hit*weights[:,None,:]).sum(2) for weights in q[2:]]
    g = (bits*q[1][:,None,:]).sum(2)
    per_room = a*(1-g)+b*g
    prob = (per_room*q[0]).sum(1)+1.e-9
    terms = [per_room,(bits*((b-a)*q[0])[:,:,None]).sum(1),
             (hit*((1-g)*q[0])[:,:,None]).sum(1),(hit*(g*q[0])[:,:,None]).sum(1)]
    grad = np.zeros_like(w)
    for j,(start,n) in enumerate(zip(STARTS,CARDS)):
        dz = q[j]*((q[j]*terms[j]).sum(1,keepdims=True)-terms[j])/prob[:,None]/len(idx)
        np.add.at(grad[j],idx[:,start:start+n],dz[:,:,None])
    return float(-np.log(prob).mean()),grad


def fit_roles(seed):
    text,x,y = reference(seed)
    names,idx,vocab = encode(text,LEX[0])
    m = len(POSITIONS)*(1+len(vocab))
    rng = np.random.default_rng(34010000+seed)
    shuffled = rng.permutation(y)
    batches = rng.integers(len(idx),size=(160,128))
    out = dict(vocab=vocab)
    for mode,labels in [('learn',y),('shuffle',shuffled)]:
        w = np.zeros((4,m))
        u,v = np.zeros_like(w),np.zeros_like(w)
        curve = []
        for t,batch in enumerate(batches,1):
            def objective(params):
                return likelihood(names[batch],idx[batch],params,x[batch],labels[batch])
            value,d = objective(w)
            if t==1:
                direction = np.random.default_rng(304).normal(size=w.shape)
                err = abs((objective(w+1.e-5*direction)[0]-objective(w-1.e-5*direction)[0])/2.e-5-(direction*d).sum())
                assert err<1.e-6
            u,v = .9*u+.1*d,.999*v+.001*d*d
            w -= .06*(u/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1.e-8)
            if t==1 or t%20==0:
                curve.append([t,value])
        out[mode] = dict(weights=w.tolist(),loss=curve,grad_error=float(err))
    return out


def train():
    src = ROOT.parent/'pasttrust_1413/results'
    assert digest(src/'fit.json')==read(src/'records.json')['fit.json']
    bank = read(src/'fit.json')['bank']
    return dict(bank=bank,hazard=.02,rate=.7,floor=.05,models={str(k):fit_roles(k) for k in SEEDS})


def scenario(seed):
    rng = np.random.default_rng(34020000+seed)
    order = np.stack([rng.permutation(32) for _ in range(16)]).reshape(16,4,8)
    cases = [worlds(34030000+seed+100*j,4) for j in range(4)]
    truth = np.stack([v[0]%4 for v in cases],1)
    roles,physical,replies = [],[],[]
    for t in range(24):
        for op in range(4):
            for j,(_,x,l,r,_,bad) in enumerate(cases):
                roles.append(np.column_stack((np.full(16,j),np.full(16,op),l[:,t,op],r[:,t,op])))
                physical.append(x[:,t,op])
                replies.append(bad[:,t,op])
    slots = rng.integers(4,size=(32,16,4))
    slots[:,:,3] = (slots[:,:,2]+rng.integers(1,4,size=(32,16)))%4
    q = rng.integers(4,size=(32,16,8))
    q[:,:,4:] %= 2
    other = q.copy()
    t,i = np.indices((32,16))
    other[t,i,4+truth[i,slots[:,:,0],4+slots[:,:,1]]] ^= 1
    return (order,truth,np.concatenate((np.array(roles),slots),0),np.array(physical),np.array(replies),
            np.concatenate((q,other),0))


def answers(table,roles,physical):
    room,lamp,off,on = roles.transpose(2,0,1)
    t,i = np.indices(room.shape)
    bit = physical[t,i,4+table[i,room,4+lamp]]
    return physical[t,i,table[i,room,np.where(bit,on,off)]]


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    before=time.perf_counter_ns()
    result=train()
    duration=time.perf_counter_ns()-before
    if len(sys.argv)==1:
        assert result==read(ROOT/'results/fit.json')
    else:
        save(Path(sys.argv[1]),'fit.json',result)
        save(Path(sys.argv[1]),'fit-time.json',dict(ns=duration))
    print('Locked instructions',len(result))
