"""Verify role choices from raw text, replay in query space and independently answer paired tests."""
from pathlib import Path
import sys
import re
import numpy as np
from train import ROOT,read,LEX,render
from learnupdate_1395.audit import data
from textkeys_1414.train import likelihood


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


STYLES = ('old','recent','hybrid')
METHODS = ('frozen','pairs','ramp','lamp','pans','abrupt','shuffle')


def independent(texts,roles,model):
    letters = LEX[1]
    vocabulary = model['vocab']
    lookup = {ch:i+1 for i,ch in enumerate(vocabulary)}
    n = len(lookup)+1
    novel = {z:10*n+1+j for j,z in enumerate(model['params'])}
    features = np.full((len(texts),7,28),10*n,dtype=int)
    labels = []
    for i,text in enumerate(texts):
        assert stated_roles(text,letters)==roles[i].tolist()
        slots = [j for group in letters for j,c in enumerate(text) if c in group]
        assert len(slots)==7 and len(set(slots))==7
        labels.append([group.index(c) for group in letters for c in text if c in group])
        masked = '◇'*6+''.join('□' if j in slots else c for j,c in enumerate(text))+'◇'*4
        for j,pos in enumerate(slots):
            chars = masked[pos:pos+6]+masked[pos+7:pos+11]
            features[i,j,:10] = [lookup.get(c,0)+n*k for k,c in enumerate(chars)]
            count = 10
            for size in (1,2):
                for start in range(11-size):
                    if start==5 and size==2:
                        continue
                    fragment = chars[start:start+size]
                    if all(c in lookup for c in fragment):
                        continue
                    key = f'{start}:{fragment}'
                    if key in novel:
                        features[i,j,count] = novel[key]
                        count += 1
    return np.asarray(labels),features


def scores_for(matrix,x):
    return [np.take(matrix[j],x[:,a:b]).sum(axis=-1)
            for j,(a,b) in enumerate(((0,2),(2,4),(4,7),(4,7)))]


def check_support(seed,model,original):
    assert model['vocab']==original['vocab']
    fixed = np.asarray(original['learn']['weights'])
    width = fixed.shape[1]
    terms = model['params']
    assert terms==sorted(set(terms))
    assert all(any(c not in model['vocab'] for c in k.split(':')[1]) for k in terms)
    rng = np.random.default_rng(36000000+seed)
    texts,roles,scenes = [],[],[]
    for _ in range(128):
        slots = np.r_[rng.integers(4,size=2),rng.permutation(4)[:2]]
        x = rng.integers(4,size=(4,8))
        x[:,4:] &= 1
        scenes.append(x)
        roles.append(slots)
        texts.append(render(rng,slots,'recent'))
    names,features = independent(texts,np.array(roles),model)
    assert set(features[:,:,10:].ravel())==set(range(width,width+1+len(terms)))
    actual = [x[j,(a,b)[x[j,k+4]]] for x,(j,k,a,b) in zip(scenes,roles)]
    other = np.random.default_rng(36010000+seed).permutation(actual)
    for method in METHODS:
        arm = model[method]
        weights = np.asarray(arm['weights'])
        assert np.isfinite(weights).all() and not weights[:,width].any()
        assert np.array_equal(weights[:,:width],fixed)
        assert arm['trainable']==(0 if method=='frozen' else 4*len(terms))
        y = other if method=='shuffle' else np.array(actual)
        replay = np.zeros_like(weights)
        replay[:,:width] = fixed
        if method!='frozen':
            m = np.zeros_like(weights[:,width+1:])
            v = np.zeros_like(m)
            recorded = []
            for iteration in range(80):
                ratio = min(iteration,40)/40.0
                scale = dict(pairs=[1]*4,abrupt=[int(iteration>=40)]*4,lamp=[1,ratio,1,1],
                             pans=[1,1,ratio,ratio],ramp=[ratio]*4,shuffle=[ratio]*4)[method]
                replay[:,:width] = fixed*np.array(scale)[:,None]
                value,gradient = likelihood(names,features,replay,np.array(scenes),y)
                if iteration%20==0:
                    recorded.append(value)
                g = gradient[:,width+1:]
                m = .9*m+.1*g
                v = .999*v+.001*g*g
                power = iteration+1
                replay[:,width+1:] -= .1*(m/(1-.9**power))/(np.sqrt(v/(1-.999**power))+1.e-8)
            assert np.allclose(recorded,arm['loss'][:-1],rtol=0,atol=1.e-7)
        assert np.allclose(replay,weights,rtol=0,atol=1.e-6)
        probs = []
        for logits in scores_for(weights,features):
            q = np.exp(logits-logits.max(1,keepdims=True))
            probs.append(q/q.sum(1,keepdims=True))
        y = other if method=='shuffle' else actual
        mass = np.zeros(128)
        for i,(x,ids) in enumerate(zip(scenes,names)):
            for j,k,a,b in np.ndindex(2,2,3,3):
                address = ids[4+(b if x[ids[j],4+ids[2+k]] else a)]
                if x[ids[j],address]==y[i]:
                    mass[i] += probs[0][i,j]*probs[1][i,k]*probs[2][i,a]*probs[3][i,b]
        assert abs(arm['loss'][-1]+np.log(mass+1.e-9).mean())<1.e-8


def resolve_text(seed,roles,style,model,log):
    rng = np.random.default_rng(37100000+seed+STYLES.index(style)*100)
    flat = roles.reshape(-1,4)
    texts = [render(rng,row,style) for row in flat]
    labels,x = independent(texts,flat,model)
    for method in METHODS:
        raw = log[style+'_'+method]
        assert raw['examples']==texts[::512]
        all_scores = scores_for(np.asarray(model[method]['weights']),x)
        pos = np.stack([z.argmax(1) for z in all_scores],1)+[0,2,4,4]
        chosen = np.take_along_axis(labels,pos,1)
        assert chosen.reshape(roles.shape).tolist()==raw['roles']
    if style=='old':
        assert log['old_ramp']==log['old_frozen']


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
    base_model = read(ROOT.parent/'textkeys_1414/results/fit.json')
    assert fit['bank']==base_model['bank']
    assert (fit['rate'],fit['floor'],fit['hazard'])==(.7,.05,.02)
    expected,groups,checks = {},{},{}
    worst = 0
    for seed in (282000,283000):
        log = read(root/f'{seed}.json.gz')
        model = fit['models'][str(seed)]
        prior = read(ROOT.parent/'newpairs_1415/results/fit.json')['models'][str(seed)]
        assert all(prior[k]==model[k] for k in ('vocab','params','pairs','frozen'))
        check_support(seed,model,base_model['models'][str(seed)])
        rng = np.random.default_rng(34920000+seed)
        order = np.array([rng.permutation(32) for _ in range(16)]).reshape(16,4,8)
        cases = [data(34930000+100*j+seed,4) for j in range(4)]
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
        for kind in STYLES:
            resolve_text(seed,roles,kind,model,log)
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
        for style in STYLES:
            z = summary[style+'_ramp']
            status[style] = (z['teach']>6069 and z['query']>505 and z['full']>59 and z['bothPairs']>489
                and z['controlPairs']-z['bothPairs']<=10)
            if style!='old':
                status[style+'_gain'] = z['bothPairs']>max(summary[style+'_'+k]['bothPairs'] for k in ('frozen','pairs','shuffle'))
        status['retention'] = summary['old_ramp']==summary['old_frozen']
        checks[str(seed)] = status
    assert read(root/'decisions.json.gz')==expected
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(all(v.values()) for v in checks.values()))
    print('Recounted role choices, memory changes and paired answers. Peak logit difference',worst)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
