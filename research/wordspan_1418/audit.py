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
    match = re.findall(r'(没?)(亮|灭)(时读|就查|时去读)(.)盘',text)
    assert len(place)==len(light)==1 and len(match)==2
    by_bit = {int((phase=='亮')!=bool(neg)):letters[2].index(symbol) for neg,phase,_,symbol in match}
    return [letters[0].index(place[0]),letters[1].index(light[0]),by_bit[0],by_bit[1]]


STYLES = ('read0','read1','look0','look1','long0','long1')
METHODS = ('shared','fixed','tiedshared','tiedfixed','shuffle')


def independent(texts,roles,lookup):
    letters = LEX[1]
    exact = {w:j+1 for j,w in enumerate(lookup)}
    pooled = {w:j+1 for j,w in enumerate(sorted(set(k[0]+k[2:] for k in lookup)))}
    indices = np.zeros((2,len(texts),7,18),dtype=int)
    labels = []
    for i,text in enumerate(texts):
        assert stated_roles(text,letters)==roles[i].tolist()
        slots = [j for group in letters for j,c in enumerate(text) if c in group]
        assert len(set(slots))==len(slots)==7
        labels.append([group.index(c) for group in letters for c in text if c in group])
        for j,pos in enumerate(slots):
            entries = []
            for dx,n,side in [(-1,6,'-'),(1,4,'+')]:
                for distance in range(1,n+1):
                    at = pos+dx*distance
                    if at<0 or at>=len(text) or at in slots or text[at] in '，。':
                        break
                    entries.append((side,distance-1,text[at]))
                    if distance>1:
                        start = min(at,at-dx)
                        entries.append((side,distance-1,text[start:start+2]))
            indices[0,i,j,:len(entries)] = [exact.get(s+str(k)+c,0) for s,k,c in entries]
            indices[1,i,j,:len(entries)] = [pooled.get(s+c,0) for s,_,c in entries]
    return np.asarray(labels),indices


def scores_for(matrix,x):
    return [np.take(matrix[j],x[:,a:b]).sum(axis=-1)
            for j,(a,b) in enumerate(((0,2),(2,4),(4,7),(4,7)))]


def check_support(seed,model):
    rng = np.random.default_rng(39000000+seed)
    variants = rng.permutation(np.tile([0,1,2,3],32))
    roles,scenes = [],[]
    balanced,confounded = [],[]
    for code in variants:
        slots = np.r_[rng.integers(4,size=2),rng.permutation(4)[:2]]
        x = rng.integers(4,size=(4,8))
        x[:,4:] &= 1
        scenes.append(x)
        roles.append(slots)
        order = int(rng.integers(2**31))
        balanced.append(render(np.random.default_rng(order),slots,STYLES[code]))
        other = 'look1' if code in (1,3) else 'read0'
        confounded.append(render(np.random.default_rng(order),slots,other))
    labels,idx = independent(balanced+confounded,np.tile(roles,(2,1)),model['lookup'])
    assert np.array_equal(labels[:128],labels[128:])
    assert set(idx[0].flat)==set(range(len(model['lookup'])+1))
    actual = [x[j,(a,b)[x[j,k+4]]] for x,(j,k,a,b) in zip(scenes,roles)]
    other = np.random.default_rng(39010000+seed).permutation(actual)
    for method in METHODS:
        arm = model[method]
        weights = np.asarray(arm['weights'])
        assert np.isfinite(weights).all() and not weights[:,0].any()
        share = method in ('shared','tiedshared','shuffle')
        assert weights.shape==(4,int(idx[int(share)].max())+1)
        observed = idx[int(share),128:] if method in ('tiedfixed','tiedshared') else idx[int(share),:128]
        probs = []
        for logits in scores_for(weights,observed):
            q = np.exp(logits-logits.max(1,keepdims=True))
            probs.append(q/q.sum(1,keepdims=True))
        y = other if method=='shuffle' else actual
        mass = np.zeros(128)
        for i,(x,ids) in enumerate(zip(scenes,labels[:128],strict=True)):
            for j,k,a,b in np.ndindex(2,2,3,3):
                address = ids[4+(b if x[ids[j],4+ids[2+k]] else a)]
                if x[ids[j],address]==y[i]:
                    mass[i] += probs[0][i,j]*probs[1][i,k]*probs[2][i,a]*probs[3][i,b]
        assert abs(arm['loss'][-1]+np.log(mass+1.e-9).mean())<1.e-8


def resolve_text(seed,roles,style,model,log):
    rng = np.random.default_rng(39020000+seed)
    flat = roles.reshape(-1,4)
    texts = [render(rng,row,style) for row in flat]
    labels,idx = independent(texts,flat,model['lookup'])
    for method in METHODS:
        raw = log[style+'_'+method]
        assert raw['examples']==texts[::512]
        x = idx[int(method in ('shared','tiedshared','shuffle'))]
        all_scores = scores_for(np.asarray(model[method]['weights']),x)
        pos = np.stack([z.argmax(1) for z in all_scores],1)+[0,2,4,4]
        chosen = np.take_along_axis(labels,pos,1)
        assert chosen.reshape(roles.shape).tolist()==raw['roles']
    return texts


def check_matching(versions,roles):
    for stem,tail in [('read','时读'),('look','就查'),('long','时去读')]:
        for base,positive,negative,row in zip(versions['read0'],versions[stem+'0'],versions[stem+'1'],
                                              roles.reshape(-1,4),strict=True):
            assert base.replace('时读',tail)==positive
            _,_,a,b = row
            first,second = LEX[1][2][a],LEX[1][2][b]
            opposite = positive.translate(str.maketrans(first+second,second+first))
            assert opposite.replace('亮','没亮').replace('灭','没灭')==negative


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
    base_model = read(ROOT.parent/'negcross_1417/results/fit.json')
    assert fit['bank']==base_model['bank']
    assert (fit['rate'],fit['floor'],fit['hazard'])==(.7,.05,.02)
    expected,groups,checks = {},{},{}
    worst = 0
    for seed in (282000,283000):
        log = read(root/f'{seed}.json.gz')
        model = fit['models'][str(seed)]
        check_support(seed,model)
        rng = np.random.default_rng(35820000+seed)
        order = np.array([rng.permutation(32) for _ in range(16)]).reshape(16,4,8)
        cases = [data(35830000+100*j+seed,4) for j in range(4)]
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
        versions = {kind:resolve_text(seed,roles,kind,model,log) for kind in STYLES}
        check_matching(versions,roles)
        keys = np.asarray(fit['bank'][str(seed)])
        gram = keys@keys.T
        summary = {}
        for method in ['structured']+[s+'_'+m for s in STYLES for m in METHODS]:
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
            row['reversed'] = int(np.count_nonzero(same[:,:,:2].all(2)&(parsed[:,:,2:]==roles[:,:,3:1:-1]).all(2)))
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
        for stem in ('read','look','long'):
            for suffix in ('0','1'):
                path = stem+suffix+'_shared'
                z = summary[path]
                status[path] = (z['teach']>6069 and z['query']>505 and z['full']>59 and z['bothPairs']>489
                    and z['controlPairs']-z['bothPairs']<=10 and 20*z['bothChanged']>=19*z['changed'])
        gains = {m:sum(summary[k+'_'+m]['bothChanged'] for k in ('look0','read1','long1','long0')) for m in METHODS}
        for m in ('fixed','tiedshared','shuffle'):
            status['over_'+m] = gains['shared']>gains[m]
        checks[str(seed)] = status
    assert read(root/'decisions.json.gz')==expected
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(all(v.values()) for v in checks.values()))
    print('Recounted role choices, memory changes and paired answers. Peak logit difference',worst)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
