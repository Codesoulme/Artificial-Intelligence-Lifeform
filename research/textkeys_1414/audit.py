"""Verify role choices from raw text, replay in query space and independently answer paired tests."""
from pathlib import Path
import sys
import re
import numpy as np
from train import ROOT,read,LEX,render
from learnupdate_1395.audit import data


def step(scores,gram,inds,v,y,mask=None):
    s = scores[np.arange(16)[:,None],inds]
    p = np.exp(s-s.max(-1,keepdims=True))
    p /= p.sum(-1,keepdims=True)
    outcomes = np.where(v[:,None,None,4:],v[:,None,:4,None],v[:,:4,None,None])
    dist = np.einsum('nijkc,ni,nj,nk->nc',np.eye(4)[outcomes],p[:,0],p[:,1],p[:,2])
    likelihood = (outcomes==y[:,None,None,None]).astype(float)
    a,b,g = (.98*p+.005).transpose(1,0,2)
    da = np.einsum('nijk,nj,nk->ni',likelihood,b,g)
    db = np.einsum('nijk,ni,nk->nj',likelihood,a,g)
    dg = np.einsum('nijk,ni,nj->nk',likelihood,a,b)
    posterior = (.98*p+.005)*(.05+np.stack((da,db,dg),1))**.7
    dz = np.log(posterior)-s
    ds = np.einsum('bkm,bka->bma',gram[inds],dz-dz.mean(-1,keepdims=True))
    if mask is None:
        scores += ds
    else:
        scores[mask] += ds[mask]
    return dist


def stated_roles(text,letters):
    # Literal semantic cross-check for the supplied finite grammar, only in the audit.
    place = re.findall(r'(?:^去|。去|改用|换成)(.)馆',text)
    light = re.findall(r'(?:看|只认|以)(.)灯',text)
    dark = re.findall(r'(?:灭时读|熄灭取|没亮就查)(.)盘',text)
    lit = re.findall(r'(?:亮时读|发亮取|没灭就查)(.)盘',text)
    assert all(len(v)==1 for v in (place,light,dark,lit))
    return [letters[min(j,2)].index(v[0]) for j,v in enumerate((place,light,dark,lit))]


def resolve_text(seed,roles,style,model,log):
    number = ('seen','mixed','new').index(style)
    rng = np.random.default_rng(34040000+seed+number*100)
    sentences = [render(rng,row,style) for row in roles.reshape(-1,4)]
    letters = LEX[int(style!='seen')]
    vocabulary = model['vocab']
    lookup = {ch:i+1 for i,ch in enumerate(vocabulary)}
    labels,features = [],[]
    for text,roles_expected in zip(sentences,roles.reshape(-1,4),strict=True):
        assert stated_roles(text,letters)==roles_expected.tolist()
        slots = [i for group in letters for i,c in enumerate(text) if c in group]
        assert len(slots)==7 and len(set(slots))==7
        names = [group.index(c) for group in letters for c in text if c in group]
        labels.append(names)
        masked = '◇'*6+''.join('□' if j in slots else c for j,c in enumerate(text))+'◇'*4
        windows = [masked[j:j+6]+masked[j+7:j+11] for j in slots]
        features.append([[lookup.get(c,0)+(len(vocabulary)+1)*k for k,c in enumerate(w)] for w in windows])
    tokens = np.array(labels)
    rows = np.arange(len(tokens))
    x = np.asarray(features)
    aliases = [] if number==0 else [('new_' if number==2 else '')+m for m in ['first','shuffle']]
    for method in [style]+aliases:
        assert log[method]['examples']==sentences[::512]
        matrix = np.array(model['shuffle' if method.endswith('shuffle') else 'learn']['weights'])
        pred = []
        for j,(left,right) in enumerate([(0,2),(2,4),(4,7),(4,7)]):
            scores = np.take(matrix[j],x[:,left:right]).sum(axis=2)
            if method.endswith('first'):
                scores.fill(0)
            candidates = np.asarray(log[method]['roles']).reshape(-1,4)[:,j]
            assert np.array_equal(tokens[rows,scores.argmax(-1)+left],candidates)
            pred.append(candidates)
        assert np.stack(pred,1).reshape(roles.shape).tolist()==log[method]['roles']


def answer(table,slots,values):
    origin = slots[:,:,0]
    relevant = table[np.arange(16)[None,:],origin]
    addresses = relevant.copy()
    addresses[:,:,4:] += 4
    physical = np.take_along_axis(values,addresses,2)
    idx = np.stack((4+slots[:,:,1],slots[:,:,2],slots[:,:,3]),2)
    which,a,b = np.take_along_axis(physical,idx,2).transpose(2,0,1)
    return np.where(which,b,a)


def audit(root):
    fit = read(root/'fit.json')
    assert fit['bank']==read(ROOT.parent/'pasttrust_1413/results/fit.json')['bank']
    assert (fit['rate'],fit['floor'],fit['hazard'])==(.7,.05,.02)
    expected,groups,checks = {},{},{}
    worst = 0
    for seed in (282000,283000):
        log = read(root/f'{seed}.json.gz')
        model = fit['models'][str(seed)]
        for k in ('learn','shuffle'):
            assert model[k]['grad_error']<1.e-6 and model[k]['loss'][-1][0]==160
        rng = np.random.default_rng(34020000+seed)
        order = np.array([rng.permutation(32) for _ in range(16)]).reshape(16,4,8)
        cases = [data(34030000+100*j+seed,4) for j in range(4)]
        truth = np.stack([case[0]%4 for case in cases],1)
        lessons = []
        for t in range(24):
            for op in range(4):
                for j,(_,x,l,r,_,y) in enumerate(cases):
                    lessons.append((np.array([[j,op,ll,rr] for ll,rr in zip(l[:,t,op],r[:,t,op])]),x[:,t,op],y[:,t,op]))
        test = rng.integers(0,4,(32,16,4))
        test[:,:,3] = (test[:,:,2]+rng.integers(1,4,(32,16)))%4
        roles = np.concatenate((np.stack([row[0] for row in lessons]),test))
        q = rng.integers(0,4,(32,16,8))
        q[:,:,4:] &= 1
        alternate = q.copy()
        for t,line in enumerate(test):
            for i,(j,k,_,_) in enumerate(line):
                alternate[t,i,4+truth[i,j,4+k]] ^= 1
        queries = np.concatenate((q,alternate))
        task = np.concatenate((test,test))
        targets = answer(truth,task,queries)
        for kind in ('seen','mixed','new'):
            resolve_text(seed,roles,kind,model,log)
        keys = np.asarray(fit['bank'][str(seed)])
        gram = keys@keys.T
        summary = {}
        for method in ('structured','seen','mixed','new','shuffle','first','new_first','new_shuffle'):
            clean = method=='structured'
            parsed = roles if clean else np.asarray(log[method]['roles'])
            raw = np.array(log['structured'] if clean else log[method]['scores'])
            s = np.zeros((16,32,4))
            for t,(_,x,y) in enumerate(lessons):
                j,k,a,b = parsed[t].T
                address = order[np.arange(16),j]
                inds = address[np.arange(16)[:,None],np.stack([a,b,k+4],1)]
                step(s,gram,inds,x,y)
            gap = abs(s[np.arange(16)[:,None,None],order]-raw).max()
            assert gap<1.e-5,gap
            worst = max(worst,float(gap))
            memory = raw.argmax(3)
            if clean:
                base = memory
                continue
            same = parsed==roles
            readback = np.concatenate((parsed[384:],parsed[384:]))
            row = dict(zip(('room','lamp','left','right'),same.sum((0,1)).tolist()))
            row.update(teach=int(same[:384].all(2).sum()),query=int(same[384:].all(2).sum()),
                       full=int((memory==truth).all(2).sum()),direct=int((base==truth).all(2).sum()))
            changing = np.not_equal(*np.split(targets,2))
            row.update(colocated=int(np.count_nonzero(np.diff(parsed[:384,:,2:],axis=-1)==0)),
                       changed=int(np.count_nonzero(changing)))
            paths = {}
            for k,table,slots in [('both',memory,readback),('write',memory,task),('read',base,readback),
                                  ('control',base,task),('perfect',truth,readback)]:
                hit = answer(table,slots,queries)==targets
                row[k] = int(hit.sum())
                paired = hit.reshape(2,32,16).all(0)
                row[k+'Pairs'] = int(paired.sum())
                row[k+'Changed'] = int(paired[changing].sum())
                paths[k] = paired.flatten().tolist()
            buckets = [0]*16
            for flags in zip(*(paths[path] for path in ('control','read','write','both')),strict=True):
                buckets[int(''.join(str(int(x)) for x in flags),2)] += 1
            row['paths'] = buckets
            summary[method] = row
            expected[f'{seed}/{method}'] = row
        groups[str(seed)] = summary
        status = {}
        for method in ('new','mixed'):
            z = summary[method]
            prefix = 'new_' if method=='new' else ''
            status[method] = (z['teach']>6069 and z['query']>505 and z['full']>59 and z['bothPairs']>489
                and z['controlPairs']-z['bothPairs']<=10 and all(z['bothPairs']>summary[prefix+name]['bothPairs'] for name in ('first','shuffle')))
        checks[str(seed)] = status
    assert read(root/'decisions.json.gz')==expected
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(all(v.values()) for v in checks.values()))
    print('Recounted role choices, memory changes and paired answers. Peak logit difference',worst)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
