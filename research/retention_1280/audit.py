"""Independent text reconstruction and numerical checks for sequential transfer."""
from pathlib import Path
import sys
import math
from collections import Counter
import numpy as np
from train import ROOT,read,PARENT,objective


def gradient():
    rng=np.random.default_rng(1280)
    d=rng.normal(size=(13,17))
    z=rng.normal(size=(13,2,3))
    y=np.arange(13)%3
    w=rng.normal(size=17)
    loss,grad=objective(d,z,w,y)
    for v in rng.normal(size=(8,17)):
        a,b=[objective(d,z,w+sign*1e-5*v,y)[0] for sign in (1,-1)]
        assert abs((a-b)/2e-5-grad@v)<1e-7


def restore(row,k):
    forms={'A':['要讲','别讲'],'B':['别略过','要略过'],'mixA':['要讲','要略过'],
           'mixB':['别略过','别讲'],'synA':['要说','别说'],'synB':['别跳过','要跳过']}
    a=[]
    for s in row['text'][:-1].split('，'):
        wording=forms[k.split('Tail')[0]]['请勿'.index(s[0])]
        body=s[s.index('的')+1:]
        assert body in ('方向','方位','去向')
        x=s[1:].removeprefix('讲').removeprefix('提供')
        a.append(('关于'+x+wording) if k.endswith('Tail') else ('这项'+wording+x))
    return dict(row,text=a[0]+'，'+a[1]+'。')


def old_training():
    out=[r['text'] for r in read(ROOT.parent/'mandarin_1278/support.json.gz')['items']]
    banks=[]
    for i in range(3):
        time=('上次 上回 最近一次' if i==0 else '此刻 现在 当前').split()
        verbs=('估计 推断 推测' if i==1 else '确认 查实 核实').split()
        banks.append([t+v+'的'+n for j,t in enumerate(time) for k,v in enumerate(verbs)
                      for h,n in enumerate(('去向','方向','方位')) if (j+k+h)%3==1])
    for i,j in ((0,1),(0,2),(1,2)):
        for a,b in zip(banks[i],banks[j][1:]+banks[j][:1]):
            for x,y in ((a,b),(b,a)):
                out.extend(['请讲'+x+'，勿讲'+y+'。','勿讲'+y+'，请讲'+x+'。'])
    return {'old':out,**{k:[restore(dict(text=s),k)['text'] for s in out[28:]] for k in 'AB'}}


def counts(s,single):
    z=Counter(s)
    if not single:
        z.update(a+b for a,b in zip(s,s[1:]))
    return z


def history_matrix(texts,h,single):
    rows=[]
    for t in texts:
        x,y=t[:-1].split('，')
        c=counts(x,single)
        c.subtract(counts(y,single))
        assert set(c)<=set(h['vocab'])
        rows.append([c[k] for k in h['vocab']])
    return np.asarray(rows,dtype=float)


def audit(root):
    gradient()
    fit=read(root/'fit.json')
    decisions=read(root/'decisions.json.gz')
    score=read(root/'score.json')
    prior=read(PARENT/'decisions.json.gz')['data']
    models=read(PARENT/'fit.json')
    bank=old_training()
    data=decisions['data']
    assert data['old']==prior['old']+prior['fresh']
    assert set(data)==set('old A B ATail BTail synA synB mixA mixB'.split())
    for k in data:
        if k!='old':
            assert data[k]==[restore(r,k) for r in prior['fresh']]
    names=set()
    checks={}
    for task in ('normal','reverse'):
        src=models['extended/'+task]
        alpha=src['alphabet']
        old=src['models']['gate']
        def content(s):
            return [math.fsum(a*b for a,b in zip([s[1:].count(c) for c in alpha]+[1],v,strict=True))
                    for v in zip(*old['w'])]
        clauses={s for rows in data.values() for r in rows for s in r['text'][:-1].split('，')}
        vals={s:content(s) for s in clauses}
        texts={k:[r['text'][:-1].split('，') for r in rows] for k,rows in data.items()}
        legacy=prior['old']+prior['fresh']
        def verify(name,w,mode,drift):
            names.add(name)
            result=decisions['outputs'][name]
            assert abs(result['drift']-drift)<1e-10 and set(result['parts'])==set(data)
            gate={s:math.fsum(w.get(token,0.)*n for token,n in counts(s[:1] if mode=='first' else s,mode in ('single','first')).items())
                  for s in clauses}
            for k,rows in data.items():
                d=result['parts'][k]
                pred=list(map(int,d['pred']))
                assert len(rows)==len(pred)==len(d['side'])
                bad=set()
                forced=refused=wrong=tied=0
                for i,(x,y) in enumerate(texts[k]):
                    t=gate[x]-gate[y]
                    a=1/(1+math.exp(-t))
                    v=[a*l+(1-a)*r for l,r in zip(vals[x],vals[y])]
                    assert 0<=pred[i]<3 and max(v)-v[pred[i]]<1e-10
                    side=d['side'][i]
                    assert side in 'LR=' and (abs(t)<1e-11 or side==('L' if t>0 else 'R'))
                    expected='L' if (legacy if k=='old' else prior['fresh'])[i]['text'][0]==('请' if task=='normal' else '勿') else 'R'
                    tied+=side=='='
                    wrong+=side not in (expected,'=')
                    if pred[i]!=rows[i][task]:
                        bad.add(i)
                        forced+=rows[i][task]==2
                        refused+=pred[i]==2
                assert score['groups'][name][k]==dict(n=len(rows),errors=len(bad),forced=forced,
                    refused=refused,ties=tied,wrongSide=wrong,
                    flips=sum(a!=b for a,b in zip(pred[::2],pred[1::2])),
                    quartets=sum(not bad.intersection(range(i,i+4)) for i in range(0,len(rows),4)))
        verify(task+'/first',dict(zip(alpha,old['g'])),'first',0.)
        for order in ('AB','BA'):
            passed=True
            for method in ('project','direct','single','replay'):
                path=task+'/'+order+'/'+method
                history=[]
                prev=None
                for step,h in enumerate(fit[path]):
                    tag=path+'/'+str(step)
                    w=dict(zip(h['vocab'],h['w'],strict=True))
                    drift=0.
                    if step:
                        mat=history_matrix(history,h,method=='single')
                        dw=np.array([v-prev.get(k,0.) for k,v in w.items()])
                        drift=float(abs(mat@dw).max())
                    else:
                        assert all(w.get(c)==g for c,g in zip(alpha,old['g']))
                    history+=bank[('old',*order)[step]]
                    if method=='project':
                        q=np.array(h['basis'])
                        mat=history_matrix(history,h,False)
                        assert np.linalg.matrix_rank(mat,tol=1e-8)==len(q)
                        assert np.max(abs(q@q.T-np.eye(len(q))))<1e-9
                        assert np.max(abs(mat-mat@q.T@q))<1e-9
                    verify(tag,w,method,drift)
                    prev=w
                    keys=['old']+[p for c in order[:step] for p in (c,c+'Tail')]
                    if step==2:
                        keys+=['mixA','mixB']
                    errors=sum(score['groups'][tag][k]['errors'] for k in keys)
                    if method=='project' and step and (errors or drift>1e-8):
                        passed=False
                    if method in ('single','direct') and step==2 and not errors:
                        passed=False
            checks[task+'/'+order]=passed
    assert set(decisions['outputs'])==set(score['groups'])==names and len(names)==50
    assert score['checks']==checks and score['keep']==all(checks.values())
    print('Checked gradients, row spans, drift, counterfactual clauses and all output classes.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
