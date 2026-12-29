"""Verify role choices from raw text, replay in query space and independently answer paired tests."""
from pathlib import Path
import sys
import json
import hashlib
import re
import numpy as np
from train import ROOT,read,labels,questions
from textkeys_1414.train import LEX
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
METHODS = ('continuous','restored','repeat','half','zero','other','rotate','empty')


def decode(seed,roles,code,condition,model):
    texts = questions(seed,roles,code,condition)
    assert len(texts)==7168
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
    logits = scores_for(np.asarray(model['shared']['weights']),ids[1])
    pick = np.stack([val.argmax(1) for val in logits],1)
    return words,pick


def replay_names(words,choices):
    indices = np.full((448,16,4),-1,dtype=int)
    halfway,registries = [],[]
    for i in range(16):
        tables = [dict() for _ in range(3)]
        for t in range(448):
            n = 16*t+i
            chosen = [(j,words[n][j][position]) for j,position in zip(KINDS,choices[n])]
            if t<384:
                for group,key in chosen:
                    if len(tables[group])<4:
                        tables[group].setdefault(key,len(tables[group]))
            if t==191:
                halfway.append([list(tab) for tab in tables])
            for k,(j,key) in enumerate(chosen):
                if key in tables[j]:
                    indices[t,i,k] = tables[j][key]
        registries.append([list(tab) for tab in tables])
    return halfway,registries,indices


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
    original = read(ROOT.parent/'nametable_1419/results/fit.json')
    expected,groups,checks = {},{},{}
    worst = 0
    for seed in (282000,283000):
        log = read(root/f'{seed}.json.gz')
        model = original['models'][str(seed)]
        vocab = sorted(set(item[0]+item[2:] for item in model['lookup']))
        assert fit['models'][str(seed)]==dict(tokens=vocab,weights=model['shared']['weights'],
                                             bank=original['bank'][str(seed)])
        rng = np.random.default_rng(36820000+seed)
        for _ in range(16):
            rng.permutation(32)
        cases = [data(36830000+100*j+seed,4) for j in range(4)]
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
        code = labels(seed+500000)
        words,positions = decode(seed+500000,roles,code,'extra',model)
        first,names,slots = replay_names(words,positions)
        keys = np.array(original['bank'][str(seed)])
        gram = keys@keys.T
        s = np.zeros((16,32,4))
        for t,(_,x,y) in enumerate(lessons):
            valid = slots[t].min(axis=1)>=0
            j,k,a,b = np.maximum(slots[t],0).T
            loc = j[:,None]*8+np.stack([a,b,k+4],1)
            step(s,gram,loc,x,y,valid)
            if t in (191,383):
                snap = log['first' if t==191 else 'state']
                assert set(snap)=={'names','matrix'} and snap['names']==(first if t==191 else names)
                matrix = np.array(snap['matrix'])
                assert matrix.shape==(16,32,4)
                gap = float(abs(keys@matrix-s).max())
                assert gap<1.e-5
                worst = max(worst,gap)
        encoded = json.dumps(log['state'],sort_keys=True,separators=(',',':'),ensure_ascii=False).encode('utf8')
        assert len(encoded)==log['size'] and hashlib.sha256(encoded).hexdigest()==log['full_sha256']
        queries = np.concatenate([q,alternate,q])
        stats = {}
        for method in METHODS:
            state = log['first' if method=='half' else 'state']
            addresses = np.asarray(state['matrix'])
            if method=='other':
                addresses = np.roll(addresses,-1,axis=0)
            if method=='zero':
                addresses = np.zeros_like(addresses)
            table = (keys@addresses).argmax(2).reshape(16,4,8)
            parsed = np.full((64,16,4),-1,dtype=int)
            for r in range(64):
                for i in range(16):
                    n = 6144+16*r+i
                    for k,(group,pos) in enumerate(zip(KINDS,positions[n])):
                        registered = state['names'][i][group]
                        wanted = words[n][group][pos]
                        if method!='empty' and wanted in registered:
                            parsed[r,i,k] = (registered.index(wanted)-int(method=='rotate'))%len(registered)
            ids = np.concatenate([parsed[:32],parsed])
            predicted = answer(table,np.maximum(ids,0),queries)
            predicted[(ids<0).any(2)] = -1
            assert predicted.tolist()==log['predictions'][method]
            ok = predicted[:64]==targets
            pair = ok[:32]&ok[32:]
            changing = targets[:32]!=targets[32:]
            row = dict(size=len(encoded),right=int(ok.sum()),pairs=int(pair.sum()),
                       changed=int(changing.sum()),hit=int(pair[changing].sum()),
                       missing=int((predicted[:64]==-1).sum()),rejected=int((predicted[64:]==-1).sum()))
            expected[f'{seed}/{method}'] = row
            stats[method] = row
        groups[str(seed)] = stats
        z = stats['restored']
        checks[str(seed)] = dict(repeat=stats['repeat']==stats['continuous']==z,
            accuracy=z['pairs']>489 and 20*z['hit']>=19*z['changed'],
            known=z['missing']==0 and z['rejected']==512 and stats['empty']['missing']==1024,
            dependence=z['pairs']-max(stats[m]['pairs'] for m in ('other','rotate','zero'))>=200)
    assert read(root/'decisions.json.gz')==expected
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(all(v.values()) for v in checks.values()))
    print('Recounted role choices, memory changes and paired answers. Peak logit difference',worst)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
