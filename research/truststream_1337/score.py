"""Score transient errors, settled behavior and total cost separately."""
from pathlib import Path
import sys
import time
from train import (read,save,digest,ROOT,SEEDS,MAIN,CASES,CUT,tasks,fit_model,
                   Evidence,memory,sequence,observations,quantize,np)


def filter_model(signals,k):
    sync=np.full(6,.5)
    probs=[]
    for x in signals:
        probs.append(sync+(1-sync)/k)
        post=np.where(x>0,sync/(sync+(1-sync)/k),0.)
        sync=.1+.8*post
    return np.array(probs)


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for seed in map(str,SEEDS):
        raw=read(root/(seed+'.json.gz'))
        params,trace=fit_model(int(seed))
        assert trace==raw['trace']
        for key,a,b,c,sync in tasks(fit):
            rec=raw['records'][key]
            k=int(key.split('/')[0])
            signals=np.where(a==b,1.,-1.)
            obs=observations(a,b)
            mem=Evidence.restore(rec['state'])
            assert mem.active()==obs[:48]
            first,h=sequence(params,signals[:8])
            state=np.array(rec['hidden'])
            assert np.array_equal(state,h[-1])
            last,_=sequence(params,signals[8:],state)
            p=np.vstack([first,last])
            assert quantize(p)==rec['p']
            for row in obs[48:]:
                mem.write(row,mem.version)
            for j in reversed(range(48,96)):
                mem.write(None,mem.version,j)
            assert mem.active()==obs[:48] and mem.tables==memory(obs[:48]).tables
            replay=np.array([y*2-1 for x,y in mem.active()],float).reshape(8,6)
            restored=sequence(params,replay)[1][-1]
            assert np.array_equal(restored,state) and np.array_equal(sequence(params,signals[8:],restored)[0],last)
            actions=dict(rnn=p>=CUT,shuffled=np.roll(p,1,axis=1)>=CUT,reset=np.broadcast_to(p[0]>=CUT,p.shape),
                         last=np.vstack([np.zeros(6,bool),signals[:-1]>0]),always=np.ones_like(sync),
                         defer=np.zeros_like(sync),bayes=filter_model(signals,k)>=CUT,oracle=sync)
            rows[seed+'/'+key]=dict(match=(a==c).tolist(),sync=sync.tolist(),methods={m:v.tolist() for m,v in actions.items()})
    return rows


def score(rows,fit):
    groups={}
    phases={}
    checks={}
    for key,row in rows.items():
        seed,width,case,_=key.split('/')
        label=f'{seed}/{width}/{case}'
        g=groups.setdefault(label,{})
        for name,acts in row['methods'].items():
            z=g.setdefault(name,dict(n=0,correct=0,wrong=0,defer=0,cost=0,sync=0,sync_ok=0))
            age=[-1]*6
            for t,(actions,linked,truth) in enumerate(zip(acts,row['sync'],row['match'])):
                for j,(a,s,y) in enumerate(zip(actions,linked,truth)):
                    z['n']+=1
                    z['correct']+=a and y
                    z['wrong']+=a and not y
                    z['defer']+=not a
                    z['cost']+=1 if not a else 0 if y else 4
                    z['sync']+=s
                    z['sync_ok']+=s and a and y
                    if t and s!=row['sync'][t-1][j]:
                        age[j]=0
                    elif age[j]>=0:
                        age[j]+=1
                    if case in ('once','twice') and age[j]>=0:
                        phase=f'{label}/{int(s)}/{min(age[j],3)}'
                        v=phases.setdefault(phase,{}).setdefault(name,[0,0,0])
                        v[0]+=1
                        v[1]+=a and y
                        v[2]+=a and not y
    for seed in map(str,SEEDS):
        for width in fit['widths']:
            pref=f'{seed}/{width}/'
            for case in CASES[:3]:
                k=pref+case
                g=groups[k]
                z=g[MAIN]
                checks[k+'/cost']=all(z['cost']<g[m]['cost'] for m in ('reset','shuffled','defer'))
                checks[k+'/sync']=10*z['sync_ok']>=7*z['sync']
                if case!='steady':
                    n,_,bad=phases[k+'/0/3'][MAIN]
                    checks[k+'/stop']=10*bad<=n
                    n,ok,_=phases[k+'/1/3'][MAIN]
                    checks[k+'/recover']=100*ok>=85*n
            def total(m,f):
                return sum(groups[pref+c][m][f] for c in CASES[:3])
            checks[pref+'filter']=20*(total(MAIN,'cost')-total('bayes','cost'))<=total(MAIN,'n')
    return dict(groups=groups,phases=phases,checks=checks,keep=all(checks.values()))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    start=time.perf_counter_ns()
    model=read((Path(sys.argv[2]) if len(sys.argv)>1 else ROOT/'results')/'fit.json')
    rows=evaluate(model,Path(sys.argv[2]) if len(sys.argv)>1 else ROOT/'results')
    doc=score(rows,model)
    duration=time.perf_counter_ns()-start
    if len(sys.argv)==1:
        root=ROOT/'results'
        assert rows==read(root/'decisions.json.gz') and doc==read(root/'score.json')
        assert all(digest(root/k)==v for k,v in read(root/'records.json').items())
    else:
        root=Path(sys.argv[1])
        save(root,'decisions.json.gz',rows)
        save(root,'score.json',doc)
        save(root,'score-time.json',dict(ns=duration))
    print('Checked response transfer',doc['keep'])
