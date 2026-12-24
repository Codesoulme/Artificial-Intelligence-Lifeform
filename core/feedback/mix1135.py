"""Matched training histories and new out-of-distribution source delays."""
import numpy as np
from probe1131 import N,T,LAG,generate
from measure1132 import PART,Filter
from recurrent1133 import Channel,visible,simulate,stats,history,initialize,learn_loss
from shift1134 import interval

CASES=('ordinary','training','coherent','delay','on_change')
FEEDBACK=('full','sparse')
ARMS=('mixed','old','linear_mix','linear_old','filter')


def scene(d,seed):
    rng=np.random.default_rng(seed);t=np.arange(T)[:,None];r=np.arange(N)
    key=d['keys'];current=d['truth'][t,r,key];past=d['truth'][np.maximum(t-3,0),r,key]
    previous=d['truth'][np.maximum(t-1,0),r,key]
    wrong=(current+rng.integers(1,4,size=current.shape))%4
    cover=rng.random((T,N))<.375
    latency=rng.random((T,N))<.375
    pressure=rng.random((T,N))<np.where(previous!=current,.9,.1)
    first=rng.permutation(N)<N//2
    return dict(current=current,past=past,alternate=wrong,coherent=cover,
                delay=latency,on_change=pressure,half=first)


def collect(d,env,case,group):
    r=np.arange(N);chan=Channel(N);items=[];flips=[]
    for t in range(T):
        now=env['current'][t];key=d['keys'][t];claim=d['claim'][t];feedback=visible(d,group,t,r)
        def observe(sel):
            v=d['votes'][t];raw=d['shared'][t]
            if case=='training':v=raw
            if case=='mixed':v=np.where(env['half'][:,None],v,raw)
            error=v[r[:,None],sel]!=d['valid'][t,:,None]
            source=now
            if case in ('delay','on_change'):
                source=np.where(env[case][t],env['past'][t],now)
            obs=PART[4:7,source].T^error
            if case in ('coherent','mixed'):
                changed=env['coherent'][t]&(env['half'] if case=='mixed' else True)
                obs=np.where(changed[:,None],PART[4:7,env['alternate'][t]].T,obs)
            flips.append(obs!=PART[4:7,now].T)
            return obs
        packet=chan.ask(t,key,claim,feedback,d['explore'][t],observe);items.append(packet)
    for t,e in enumerate(items):e['target']=items[t+LAG]['y'] if t+LAG<T else np.full(N,-1)
    return items,np.array(flips)


def train(i,tick=lambda:None):
    rng=np.random.default_rng(113300+i);orig=rng.integers(4,size=10);d=generate(200+i,orig)
    init=np.tile(orig,(N,1));init[:,0]=(init[:,0]+rng.integers(1,4,N))%4
    base=[history(d,g) for g in ('full','sparse','shared')]
    env=scene(d,113510+i)
    mixed=collect(d,env,'mixed','full')[0]
    for t,e in enumerate(mixed):
        for k in ('target','msg','claim','key','apply','past','y'):assert np.array_equal(e[k],base[2][t][k])
        assert np.array_equal(e['bits'][~env['half']],base[2][t]['bits'][~env['half']])
    groups=base[:2]+[mixed];states=np.tile(init,(3,1))
    data=[{k:np.concatenate([g[t][k] for g in groups]) for k in groups[0][t]} for t in range(T)]
    bank={};loss={}
    for arm in ('mixed','linear_mix'):
        w=initialize(113300+i,arm=='linear_mix');m={k:np.zeros_like(v) for k,v in w.items()};v={k:z.copy() for k,z in m.items()}
        for j in range(1,81):
            tick();_,g=learn_loss(w,data,states)
            for k in w:
                m[k]=.9*m[k]+.1*g[k];v[k]=.999*v[k]+.001*g[k]**2
                w[k]-=.035*(m[k]/(1-.9**j))/(np.sqrt(v[k]/(1-.999**j))+1.e-8)
        bank[arm]=w;loss[arm]=float(learn_loss(w,data,states,False))
    return bank,loss,np.stack([p['target'] for p in data])


def evaluate(i,weights,tick=lambda:None):
    rng=np.random.default_rng(113580+i);orig=rng.integers(4,size=10);initial=orig.copy();initial[0]=(initial[0]+rng.integers(1,4))%4
    d=generate(600+i,orig);env=scene(d,113590+i);rows={};passed=True
    for g in FEEDBACK:
        rows[g]={}
        for case in CASES:
            tick();items,error=collect(d,env,case,g)
            control=Filter(initial,N,'fixed');records=[]
            for t,e in enumerate(items):
                j=iter(range(3))
                def ask(sel,q):
                    b=next(j);assert (e['sel'][:,b]==sel).all() and np.all(q==b+4)
                    return e['bits'][:,b]
                z=control.advance(t,e['key'],e['claim'],None if t<LAG else e['y'],d['explore'][t],ask)
                records.append(np.column_stack((z[:,0],z[:,2],z[:,4],control.belief.argmax(2))).astype('i1'))
            late={};results={}
            for arm in ARMS:
                tr=np.array(records) if arm=='filter' else simulate(items,initial,{'net':weights[arm]},'net')
                m,late[arm]=stats(d,tr)
                pred=tr[np.arange(T)[:,None],np.arange(N),3+d['keys']]
                lag=env[case]&(env['past']!=env['current']) if case in ('delay','on_change') else np.zeros((T,N),bool)
                m['affected']=int(lag.sum());m['lag_right']=int((lag&(pred==env['current'])).sum())
                m['lag_old']=int((lag&(pred==env['past'])).sum());results[arm]=m
            for arm in ARMS:results[arm]['diff']=interval(late['mixed']-late[arm])
            q=results['mixed'];gate=q['late']>.9 and q['wrong']<=.05*q['negative'] and q['miss']<=.10*q['need']
            if case=='coherent':relative=min(results[a]['diff'][0] for a in ('old','linear_mix'))>0
            elif case=='training':relative=True
            else:relative=results['old']['diff'][0]>=-.02
            rows[g][case]=dict(arms=results,gate=bool(gate),relative=bool(relative),error=float(error.mean()))
            passed=passed and relative and gate
    return dict(groups=rows,passed=bool(passed))
