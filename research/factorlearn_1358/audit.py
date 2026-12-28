"""Independently derive factors from complete traces; check learned and fixed predictions."""
from pathlib import Path
import math
import sys
import numpy as np
from train import ROOT,read
from questionvalue_1356.audit import design,allowed,vector,forward,world,combine
PROBS=('prior','local','one','fixed','trained')
METHODS=PROBS+('legacy','random','balance')
FIXED=[1.]*4+[0.]*3
INITIAL=[1.]*4+[.1]*3


def sig(x):
    return 1/(1+math.exp(-max(-24,min(24,x))))


def evaluate_edges(factors,size,h,panel,theta,rounds=4,override=None):
    n=2*size
    msg=[[0.]*n for _ in h]
    for t in range(rounds):
        total=list(map(sum,zip(*msg)))
        updates=[]
        for label,old in zip(h,msg):
            prob=[sig(a-b) for a,b in zip(total,old)]
            odds=[[.01,.01] for _ in range(n)]
            for edges in factors[label]:
                mass=math.prod(prob[i] if y else 1-prob[i] for i,y in edges.items())
                for j,pair in enumerate(odds):
                    if j in edges:
                        y=edges[j]
                        pair[y]+=math.prod(prob[k] if v else 1-prob[k] for k,v in edges.items() if k!=j)
                    else:
                        pair[0]+=mass
                        pair[1]+=mass
            updates.append([theta[t]*(math.log(b)-math.log(a))+(theta[t+3]*v if t else 0)
                            for (a,b),v in zip(odds,old)])
        msg=updates
    p=override if override is not None else [sig(sum(col)) for col in zip(*msg)]
    return [sum(math.prod(p[i] if y else 1-p[i] for i,y in edge.items())
                for edge in factors[q,1]) for q in panel]


def validate_training(net,u,factors,train,labels):
    examples=[(labels(p,ids),menus[0],[z for _,z in labels(p,menus[0])])
              for p,ids,menus,_ in design(u,True,3,train)]
    def loss(w,n):
        return sum((x-y)**2 for h,qs,target in examples[:n]
                   for x,y in zip(evaluate_edges(factors,3,h,qs,w),target))/(n*8)
    assert len(examples)==1280
    for key,w in [('initial',INITIAL),('final',net['params']),('fixed',FIXED)]:
        assert abs(loss(w,1280)-net[key])<1e-10
    assert all(.1<=w<=2 for w in net['params'][:4]) and all(0<=w<=.8 for w in net['params'][4:])
    for w,check in zip((INITIAL,net['params']),net['gradient'],strict=True):
        assert max(check['error'])<1e-7 and len(check['analytic'])==7
        for delta,g in zip(np.eye(7)*1e-5,check['analytic']):
            assert abs((loss(np.array(w)+delta,64)-loss(np.array(w)-delta,64))/2e-5-g)<1e-7


def audit(root):
    train=[i for i in range(64) if len(set([i%4,i//4%4,i//16]))<3]
    assert read(root/'fit.json')==dict(test=5761580,seeds=[3761580,4761580],train=train,steps=300)
    effects={}
    rows=read(root/'decisions.json.gz')
    doc=read(root/'score.json')
    checks={}
    groups={}
    for size in [3,5]:
        rules,bank,paths,masks,trace=world(size)
        full=(1<<len(rules))-1
        accept={k:combine(v) for k,v in paths.items()}
        def testsets(tests):
            return [sum(1<<i for i,w in enumerate(rules) if trace(w,q)[-1]) for q in tests]
        def decidable(condition,v):
            return not (condition&v) or condition&v==condition
        def truths(condition,ones):
            return [1 if condition&v==condition else None if condition&v else 0 for v in ones]
        def labels(person,ids):
            return [(i,int(bool(accept[i,1]&(1<<person)))) for i in ids]
        def restrict(hist):
            result=full
            for q,y in hist:
                result&=accept[q,y]
            return result
        factors={}
        for label,clusters in paths.items():
            q=bank[label[0]]
            factors[label]=[]
            for cluster in clusters:
                rule=rules[cluster.bit_length()-1]
                states=(q[0],)+trace(rule,q)
                edges={2*op+states[i]:states[i+1] for i,op in enumerate(q[1])}
                assert states[-1]==label[1] and all(rule[j]==v for j,v in edges.items())
                assert cluster==sum(1<<n for n,w in enumerate(rules) if all(w[j]==v for j,v in edges.items()))
                factors[label].append(edges)
        for seed,u in zip(('282000','283000'),(3761580,4761580)):
            data=read(root/(seed+'.json.gz'))
            legacy=read(ROOT.parent/'questionvalue_1356/results'/(seed+'.json.gz'))['nets']['learn']
            net=data['learned']
            if size==3:
                validate_training(net,u,factors,train,labels)
            k=seed+'/'+str(size)
            blocks=rows[k]
            assert len(blocks)==96
            methods={m:dict(full=0,local=0,empty=0) for m in METHODS}
            cal={m:dict(actual=0,uniform=0,regret=0) for m in PROBS}
            for (p,ids,panels,tests),rec,block in zip(design(5761580,False,size,train),data['records'][str(size)],blocks,strict=True):
                ones=testsets(tests)
                assert set(rec)==set(METHODS) and set(block)==set(METHODS)|{'cal','first'}
                stats={m:dict(actual=0,uniform=0,regret=0) for m in PROBS}
                for m in METHODS:
                    h=labels(p,ids)
                    rem=restrict(h)
                    known=[sum(decidable(rem,v) for v in ones)]
                    counts=[rem.bit_count()]
                    record=rec[m]
                    for panel,r in zip(panels,record['report'],strict=True):
                        def verify_prob(mode,s):
                            override=None
                            if mode=='local':
                                override=[sum(v)/len(v) for v in allowed(h,bank,paths,masks)]
                            turns={'prior':0,'local':0,'one':1}.get(mode,4)
                            theta=net['params'] if mode=='trained' else FIXED
                            ref=evaluate_edges(factors,size,h,panel,theta,turns,override)
                            assert len(s)==8 and all(isinstance(x,int) and 0<=x<=1000000 and
                                     abs(x-v*1e6)<=.500001 for x,v in zip(s,ref))
                            return min(range(8),key=lambda j:abs(500000-s[j]))
                        if m=='legacy':
                            opts=allowed(h,bank,paths,masks)
                            feats=[vector(i,h,opts,bank)[0] for i in panel]
                            scores=np.rint(forward(legacy,feats,False)*1e7).astype(int).tolist()
                            j=scores.index(max(scores))
                        elif m=='balance':
                            scores=[min((rem&accept[i,z]).bit_count() for z in (0,1)) for i in panel]
                            j=scores.index(max(scores))
                        elif m=='random':
                            scores=r['scores']
                            j=0
                            ref=[round((rem&accept[i,1]).bit_count()/rem.bit_count()*1e6) for i in panel]
                            targets=[v*1000000 for _,v in labels(p,panel)]
                            for mode in PROBS:
                                s=scores[mode]
                                picked=verify_prob(mode,s)
                                stats[mode]['regret']+=abs(ref[picked]-500000)-min(abs(x-500000) for x in ref)
                                for name,compare in [('actual',targets),('uniform',ref)]:
                                    stats[mode][name]+=sum((x-y)**2 for x,y in zip(s,compare))
                        else:
                            scores=r['scores']
                            j=verify_prob(m,scores)
                        assert r==dict(chosen=j,scores=scores)
                        h+=labels(p,[panel[j]])
                        rem&=accept[h[-1]]
                        counts.append(rem.bit_count())
                        known.append(sum(decidable(rem,v) for v in ones))
                    local=full
                    for i,options in enumerate(allowed(h,bank,paths,masks)):
                        local&=combine(masks[i][b] for b in options)
                    assert local&rem==rem and rem&(1<<p)
                    assert record['ids']==[q for q,_ in h] and record['ys']==[v for _,v in h]
                    check=dict(counts=counts,known=known)
                    for name,condition in [('full',rem),('local',local)]:
                        values=truths(condition,ones)
                        assert values==record[name]
                        right=32-values.count(None)
                        check[name]=dict(correct=right,wrong=0,unsafe=0,miss=known[-1]-right)
                        methods[m][name]+=right
                    assert block[m]==check
                    methods[m]['empty']+=sum(x==y for x,y in zip(counts,counts[1:]))
                assert block['cal']==stats and block['first']==rec['trained']['ids'][1]
                for mode in PROBS:
                    for key,val in stats[mode].items():
                        cal[mode][key]+=val
            groups[k]=dict(methods=methods,cal=cal)
            checks[k+'/safety']=True
            for m in ('prior','local','one'):
                checks[k+'/estimate/'+m]=cal[m]['uniform']-cal['trained']['uniform']>0
            checks[k+'/actual']=cal['one']['actual']>=cal['trained']['actual']
            for m in ('random','local','one','legacy'):
                checks[k+'/policy/'+m]=methods[m]['full']<methods['trained']['full']
            checks[k+'/balance']=methods['trained']['full']*10>=methods['balance']['full']*9
        tag=str(size)
        a,b=['282000/'+tag,'283000/'+tag]
        effects[tag]=sum(r['first']!=s['first'] for r,s in zip(rows[a],rows[b]))
        checks[tag+'/fixedEstimate']=sum(groups[i]['cal']['fixed']['uniform']-groups[i]['cal']['trained']['uniform']
                                          for i in (a,b))>0
        checks[tag+'/fixedPolicy']=sum(groups[i]['methods']['trained']['full']-groups[i]['methods']['fixed']['full']
                                        for i in (a,b))>0
    assert set(rows)==set(groups)
    assert doc==dict(groups=groups,checks=checks,effects=effects,keep=all(checks.values()))
    print('Verified training losses and gradients, policy scores, selected feedback and posterior estimates.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
