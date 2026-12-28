"""Recheck snapshot inputs, every question, learned signs and joint answer counts."""
import sys
import re
from pathlib import Path
from collections import Counter
from itertools import product
import numpy as np
from train import ROOT,read,archive,previous,parent,lessons


def memory(training):
    out=[]
    for seed,cue in ([(282000,34)] if training else product([282000,283000],[34,35])):
        data=archive('response_1267' if training else 'cycle_1268',str(seed)+'-c'+str(cue)+'.json.gz')
        for ep,row in enumerate(data['rows']):
            steps=row['steps']
            pos=[steps[i]['item'] for i in [12,13]]
            for step in range(12,len(steps)+1):
                gold=[next(z['receipt'] for z in reversed(steps[:step]) if z['item']==i) for i in pos]
                obs=steps[step-1]['read']
                answers=[]
                for i in pos:
                    assert all(v>.99 for v in obs['coverage'][4+i])
                    pairs=list(zip(*obs['score'][4+i]))
                    answers.append(max(range(4),key=lambda k:sum(pairs[k])))
                if step==12:
                    first=answers+[-1]
                out.append(dict(key=[seed,cue,ep,step],positions=pos,truth=gold+[-1],
                                initial=first,read=answers+[-1]))
    return out


def vector(s):
    return Counter([*s,*[x+y for x,y in zip(s,s[1:])]])


def verify_path(name,path,states,src,weights):
    task,order,code,action=name.split('/')
    normal=(code[int(action=='skip')]=='n')==(action=='say')
    words=[]
    for t in lessons(action):
        a,b=t[:-1].split('，')
        verb='说' if action=='say' else '跳过'
        u,v=a.split(verb)[0][3:],b.split(verb)[0][3:]
        assert u==v
        words.append(u)
        vals=[[s[1:].count(c) for c in src['alphabet']]+[1] for s in (a,b)]
        assert np.argmax(np.array(vals)@src['models']['gate']['w'],axis=1).tolist()==[0,1]
    assert words==['防止','忘记','先了解再','在免提模式下']
    assert path['tied']==dict(kept=list(range(16)),trace=[])
    assert any(x['read'][0]==x['read'][1] for x in states)
    def direction(i,world):
        bit=(world>>(3-i%4))&1
        return states[i//4]['truth'][int(bool(bit)!=normal)]
    split=[]
    for i in range(len(states)*4):
        for v in set(states[i//4]['read'][:2]):
            part={n for n in range(16) if direction(i,n)==v}
            if 0<len(part)<16:
                split.append((i,v,part))
    for world,record in enumerate(path['worlds']):
        pool=set(range(16))
        trace=[]
        while len(pool)>1:
            choices=[(abs(len(pool)-2*len(p&pool)),i,v,p) for i,v,p in split if 0<len(p&pool)<len(pool)]
            _,i,v,p=min(choices)
            trace.append([i,v,world in p])
            pool=pool&p if world in p else pool-p
        assert record==dict(trace=trace,kept=[world])
    assert path['active']==path['worlds'][3]
    expect={w:(-1 if i<2 else 1) for i,w in enumerate(words)}
    assert path['exact']==expect
    for t,s in enumerate(states):
        v=s['read'][0]
        keep=[n for n in range(16) if all((direction(4*t+i,n)==v)==(direction(4*t+i,3)==v) for i in range(4))]
        assert path['rotations'][t]==dict(kept=keep,trace=[[4*t+i,v,direction(4*t+i,3)==v] for i in range(4)])
    assert path['fixed']==(expect if len(path['rotations'][0]['kept'])==1 else dict.fromkeys(words,0))
    vocab=sorted(set(weights).union(*(vector(w) for w in words)))
    x=np.array([[vector(w)[k] for k in vocab] for w in words])
    w=np.array([weights.get(k,0.) for k in vocab])
    for _ in range(120):
        p=(1+np.tanh((1+x@w)/2))/2
        w+=np.dot([0,0,1,1]-p,x)/16
    assert set(vocab)==set(path['shared'])
    assert max(abs(w-np.array([path['shared'][k] for k in vocab])))<1e-9


def effects(s,code,old,path):
    s=re.sub('“[^”]*”','',s)
    i=next(j for j,c in enumerate(s) if c in '要别')
    j=next(j for j,c in enumerate(s) if j>i and c in '说跳')
    positive=(s[i]=='要')==(s[j]=='说')
    if s[i-1]=='不':
        positive=not positive
    if code[int(s[j]=='跳')]=='r':
        positive=not positive
    part=s[i+1:j]
    def calc(w):
        return int(np.sign(1+sum(v*w.get(k,0.) for k,v in vector(part).items())))
    base=calc(old)
    matched=[v for k,v in path['exact'].items() if k in part]
    contained=base if not matched else matched[0] if len(set(matched))==1 else 0
    return np.array([base,path['fixed'].get(part,base),calc(path['shared']),path['exact'].get(part,base),contained])*(1 if positive else -1)


def audit(root):
    fit=read(root/'fit.json')
    rows=read(root/'decisions.json.gz')
    doc=read(root/'score.json')
    old=previous('decisions.json.gz')
    start=previous('fit.json')
    heads=parent('fit.json')
    assert len(fit['states'])==56 and fit['states']==memory(True)
    states=memory(False)
    assert rows['states']==states and len(states)==288
    assert all(s['read']==s['truth'] for s in fit['states']+states)
    assert len(start)==32 and set(start)==set(fit['paths'])==set(rows['outputs'])==set(doc['groups'])
    for n,record in fit['paths'].items():
        verify_path(n,record,fit['states'],heads['extended/'+n.split('/')[0]],start[n]['models']['local'])
    for k,data in old['data'].items():
        assert rows['data'][k]==data
    for j,r in enumerate(old['data']['base'][:1944]):
        for part,p,q in [('neutral','先了解再','在免提模式下'),('extended','尽量防止','轻易忘记'),
                         ('quoted','按“防止”栏样式','按“忘记”栏样式')]:
            assert rows['data'][part][j]==dict(r,text=r['text'].replace('要','要'+p).replace('别','别'+q))
    for name,mode in [('direction','read'),('stale','initial')]:
        assert doc[name]==[[sum(s[mode][j]!=s['truth'][i] for s in states) for j in range(3)] for i in range(3)]
    checks=dict.fromkeys(start,True)
    modes=['raw','fixed','shared','exact','contains']
    for part,items in rows['data'].items():
        pairs=[r['text'][:-1].split('，') for r in items]
        bank=sorted({s for pair in pairs for s in pair})
        ix={s:j for j,s in enumerate(bank)}
        left,right=np.array([[ix[x],ix[y]] for x,y in pairs]).T
        cache={}
        for n,spec in start.items():
            task,order,code,action=n.split('/')
            if task not in cache:
                head=heads['extended/'+task]
                inputs=np.array([[s[1:].count(c) for c in head['alphabet']]+[1] for s in bank])
                cache[task]=np.argmax(inputs@head['models']['gate']['w'],axis=1)
            c=cache[task]
            path=fit['paths'][n]
            if part!='old':
                key=(code,tuple(path['shared'].values()))
                if key not in cache:
                    cache[key]=np.array([effects(s,code,spec['models']['local'],path) for s in bank])
                vals=cache[key]
                chosen=np.where((vals[left]*vals[right])==-1,(vals[left]<0).astype(int),2)
            if part in ('one','conflict'):
                gold=np.full(len(items),2)
            else:
                flip=part in ('inverse','tail','long','novel','extended')
                flags=[task=='normal' if part=='old' else (code[(j//972)%2]=='n')!=flip for j in range(len(items))]
                gold=np.array([r['normal' if flag else 'reverse'] for flag,r in zip(flags,items)])
            group=doc['groups'][n][part]
            res=rows['outputs'][n][part]
            assert set(group)==set(res)==set(modes)
            for index,m in enumerate(modes):
                pred=np.frombuffer(res[m]['pred'].encode(),np.uint8)-48
                if part=='old' or (part in old['data'] and m=='raw'):
                    assert res[m]==old['outputs'][n][part]['local']
                if part!='old':
                    side=chosen[:,index]
                    assert np.array_equal(side,np.frombuffer(res[m]['side'].encode(),np.uint8)-48)
                    assert np.array_equal(pred,np.select([side==0,side==1],[c[left],c[right]],2))
                mat=np.zeros((3,3),int)
                np.add.at(mat,(gold,pred),1)
                err=int((gold!=pred).sum())
                stale=int((mat*np.asarray(doc['stale'])).sum())
                final=int((mat*np.asarray(doc['direction'])).sum())
                metric=dict(n=len(items),errors=err,counts=mat.tolist(),direction=final,stale=stale,
                            pending=res[m]['side'].count('2'),forced=int(((gold==2)&(pred<2)).sum()),
                            refused=int(((gold<2)&(pred==2)).sum()),masked=err*288-final,
                            changed=sum(a!=b for a,b in zip(res[m]['pred'],res['raw']['pred'])))
                assert metric==group[m]
            if part in ('novel','neutral'):
                checks[n]&=not (group['exact']['errors'] or group['exact']['pending'] or group['exact']['direction'])
            elif part not in ('extended','quoted'):
                checks[n]&=group['exact']['changed']==0
    for n,ch in doc['groups'].items():
        checks[n]&=all(sum(ch[p][m]['errors'] for p in ('novel','neutral'))>0 for m in ('raw','fixed'))
    assert checks==doc['checks'] and all(checks.values())==doc['keep']
    print('Checked streams, binary questions, all sign worlds, scope and changing direction totals.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
