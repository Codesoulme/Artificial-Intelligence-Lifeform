"""Verify role choices from raw text, replay in query space and independently answer paired tests."""
from pathlib import Path
import sys
import re
import numpy as np
from train import ROOT,read,LEX,labels,questions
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


KINDS = (0,1,2,2)
METHODS = ('chosen','known','all','rotate','shuffle')


def decode(seed,roles,code,condition,model,record):
    texts = questions(seed,roles,code,condition)
    assert record['examples']==texts[::512] and len(texts)==7168
    masked,words,expected = [],[],[]
    for n,text in enumerate(texts):
        groups = [[],[],[]]
        segments = text.split('「')
        result = segments[0]
        for segment in segments[1:]:
            key,tail = segment.split('」')
            j = '馆灯盘'.index(tail[0])
            result += LEX[1][j][len(groups[j])]+tail
            groups[j].append(key)
        assert list(map(len,groups))==[2,2,3]
        t,i = divmod(n,16)
        example = t if t<416 else t-32
        correct = [code[i][j][k] for j,k in zip(KINDS,roles[example,i])]
        if t>=416:
            role = (example+i)%4
            correct[role] = code[i][KINDS[role]][8]
        expected.append([groups[j].index(key) for j,key in zip(KINDS,correct)])
        for j,group in enumerate(groups):
            assert len(set(group))==len(group)
            distractor, = [v for v in group if v not in correct]
            assert distractor in (code[i][j][:4] if condition=='clean' else code[i][j][4:8])
        masked.append(result)
        words.append(groups)
    names,ids = independent(masked,np.array(expected),model['lookup'])
    for kind in ('shared','shuffle'):
        logits = scores_for(np.asarray(model[kind]['weights']),ids[1])
        pick = np.stack([val.argmax(1) for val in logits],1)
        assert pick.tolist()==record[kind]
    return words


def replay_names(words,choices,code,method):
    indices = np.full((448,16,4),-1,dtype=int)
    registries = []
    for i in range(16):
        tables = [dict() for _ in range(3)]
        if method=='known':
            tables = [{name:k for k,name in enumerate(group[:4])} for group in code[i]]
        for t in range(448):
            n = 16*t+i
            chosen = [(j,words[n][j][position]) for j,position in zip(KINDS,choices[n])]
            if t<384:
                arrivals = chosen if method!='all' else [(j,z) for j in range(3) for z in words[n][j]]
                for group,key in arrivals:
                    if len(tables[group])!=4:
                        tables[group].setdefault(key,len(tables[group]))
            for k,(j,key) in enumerate(chosen):
                if key in tables[j]:
                    indices[t,i,k] = (tables[j][key]+int(method=='rotate' and t>=384))%4
        registries.append([list(tab) for tab in tables])
    return registries,indices


def mapping_counts(code,tables,truth,memory):
    live,extra,size,complete = 0,0,0,0
    for i,row in enumerate(tables):
        for j,items in enumerate(row):
            for key in items:
                size += len(key.encode('utf8'))
                if key in code[i][j][:4]:
                    live += 1
                else:
                    extra += 1
        for room,room_name in enumerate(code[i][0][:4]):
            if room_name not in row[0]:
                continue
            actual = memory[i,row[0].index(room_name)]
            expected = truth[i,room]
            found = []
            for k in range(8):
                j = 1 if k>=4 else 2
                key = code[i][j][k%4]
                if key in row[j]:
                    found.append(actual[row[j].index(key)+(4 if j==1 else 0)])
            complete += int(found==expected.tolist())
    return dict(live=live,extra=extra,bytes=size,full=complete)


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
    base_model = read(ROOT.parent/'wordspan_1418/results/fit.json')
    assert fit['bank']==base_model['bank']
    assert (fit['rate'],fit['floor'],fit['hazard'])==(.7,.05,.02)
    expected,groups,checks = {},{},{}
    worst = 0
    for seed in (282000,283000):
        log = read(root/f'{seed}.json.gz')
        model = fit['models'][str(seed)]
        assert model=={k:base_model['models'][str(seed)][k] for k in ('lookup','shared','shuffle')}
        rng = np.random.default_rng(36420000+seed)
        order = np.array([rng.permutation(32) for _ in range(16)]).reshape(16,4,8)
        cases = [data(36430000+100*j+seed,4) for j in range(4)]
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
        code = labels(seed)
        inputs = {k:decode(seed,roles,code,k,model,log[k]) for k in ('clean','extra')}
        keys = np.asarray(fit['bank'][str(seed)])
        gram = keys@keys.T
        summary = {}
        for name in ['structured']+[c+'_'+m for c in ('extra','clean') for m in METHODS]:
            clean = name=='structured'
            if clean:
                parsed = roles
                raw = np.array(log['structured'])
            else:
                condition,method = name.split('_')
                choice = log[condition]['shuffle' if method=='shuffle' else 'shared']
                tables,parsed = replay_names(inputs[condition],choice,code,method)
                assert tables==log[name]['tables'] and parsed.tolist()==log[name]['slots']
                raw = np.array(log[name]['scores'])
            s = np.zeros((16,32,4))
            for t,(_,x,y) in enumerate(lessons):
                valid = parsed[t].min(axis=1)>=0
                j,k,a,b = np.maximum(parsed[t],0).T
                address = order[np.arange(16),j]
                inds = address[np.arange(16)[:,None],np.stack([a,b,k+4],1)]
                step(s,gram,inds,x,y,valid)
            gap = abs(s[np.arange(16)[:,None,None],order]-raw).max()
            assert gap<1.e-5,gap
            worst = max(worst,float(gap))
            memory = raw.argmax(3)
            if clean:
                reference = answer(memory,task,queries)==targets
                continue
            scores = mapping_counts(code,tables,truth,memory)
            absent = (parsed<0).any(2)
            actual = np.concatenate([parsed[384:416]]*2)
            correct = answer(memory,np.maximum(actual,0),queries)==targets
            correct[actual.min(2)<0] = False
            paired = correct[:32]&correct[32:]
            different = targets[:32]!=targets[32:]
            scores.update(teach=6144-int(absent[:384].sum()),missing=int(absent[384:416].sum()),
                          reject=int(absent[416:].sum()),both=int(correct.sum()),bothPairs=int(paired.sum()),
                          changed=int(different.sum()),bothChanged=int(paired[different].sum()),
                          controlPairs=int(reference.reshape(2,32,16).all(0).sum()))
            expected[f'{seed}/{name}'] = scores
            summary[name] = scores
        flags = {}
        for c in ('clean','extra'):
            z = summary[c+'_chosen']
            flags[c] = (z['live']==192 and z['extra']==0 and z['teach']==6144 and z['full']>59
                and z['missing']==0 and z['reject']==512 and z['bothPairs']>489
                and z['controlPairs']-z['bothPairs']<=10 and summary[c+'_known']['bothPairs']-z['bothPairs']<=10
                and all(summary[c+'_'+m]['bothPairs']<z['bothPairs'] for m in ('rotate','shuffle')))
        flags['interference'] = summary['extra_all']['bothPairs']<summary['extra_chosen']['bothPairs']
        checks[str(seed)],groups[str(seed)] = flags,summary
    assert read(root/'decisions.json.gz')==expected
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(all(v.values()) for v in checks.values()))
    print('Recounted role choices, memory changes and paired answers. Peak logit difference',worst)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
