"""One live individual, with a serialized delayed channel and likelihood gate."""
import numpy as np
from person import Backbone,Person,public_seed,digest,encode
from adapt1139 import Gate,Channel,policy,advance,repair
from recurrent1133 import quantize,PART
from probe1131 import generate,T
from mix1135 import scene

CUT=46


def make_stream(i,world):
    original=np.array([world['notices'][1][0]]+world['values'][1:]);d=generate(1000+i,original)
    e=scene(d,114000+i);rng=np.random.default_rng(114010+i);steps=[];answers=[]
    for t in range(T):
        k=int(d['keys'][t,0]);claim=int(d['claim'][t,0]);now=int(e['current'][t,0]);past=int(e['past'][t,0])
        changed=now!=d['truth'][max(0,t-1),0,k]
        p=(0 if changed else .4) if 32<=t<64 else (.9 if changed else .1)
        age=bool(rng.random()<p);error=d['votes'][t,0]!=d['valid'][t,0]
        sensors=[(PART[4:7,j,None]^error[None,:]).tolist() for j in (past if age else now,now)]
        steps.append(dict(t=t,key=k,claim=claim,y=int(d['valid'][t-3,0]) if t>=3 else -1,
            explore=int(d['explore'][t,0]),age=age,sensors=sensors))
        answers.append(dict(values=d['truth'][t,0].tolist(),affected=age and past!=now))
    public=dict(keys=world['keys'],questions=[x[:3] for x in world['train']+world['novel']])
    return public,steps,answers


def start_from(last,weights,public,arm):
    assert digest(last['state'])==last['sha256'] and arm in ('online','half')
    state={**last['state'],'events':[]}
    return dict(state=state,origin=last['sha256'],weights=digest(weights),public=digest(public),arm=arm,t=0,extra=None)


def segment(start,expected,weights,public,steps,tick=lambda:None):
    if digest(start)!=expected or start['weights']!=digest(weights) or start['public']!=digest(public):
        raise ValueError('snapshot or dependency mismatch')
    s=start['state'];seed=s['seed'];b=Backbone(public_seed(seed));p=Person.restore(s,digest(s),'core',seed,b)
    assert not p.events
    w={a:{k:np.asarray(v) for k,v in weights[a].items()} for a in ('temporal','blind')}
    keys=public['keys'];questions=public['questions'];rules=p.transitions(questions).tolist()
    chan=Channel(1);gate=Gate(1);used=np.zeros(1,bool);aux=start['extra']
    state={**chan.state(),**vars(gate),'used':used}
    if start['t']:
        assert set(state)==set(aux)
        for k,v in state.items():
            a=np.asarray(aux[k],dtype=v.dtype);assert a.shape==v.shape;v[:]=a
    else:assert aux is None
    norms=np.linalg.norm(b.x,axis=1);inv=np.linalg.inv(b.readout[:,:3]-b.readout[:,3:]);costs=[];refused=[]
    def read(j):
        u=keys[j];scores=b.b[u]+norms[u]*(p.places[u].astype(float)@b.readout)
        return ((scores-scores[3])/.125)[None,:]
    def write(j,z):
        u=keys[j];target=.125*(z[0,:3]-z[0,3]);gap=b.b[u,:3]-b.b[u,3]
        cand=p.places.copy();cand[u]=(target-gap)@inv/norms[u];norm=float(np.linalg.norm(cand.astype(float)));costs.append(norm)
        if norm>3.6:refused.append([t,j]);return
        p.places=cand;np.testing.assert_allclose(.125*read(j)[0,:3],target,atol=2.e-5,rtol=0.)
    initial=p.directions(keys).tolist();places=initial;trace=[]
    for t,item in enumerate(steps,start['t']):
        tick();assert item['t']==t
        if t%4==0:used.fill(False)
        key,claim,y,explore,age=(np.array([item[k]]) for k in ('key','claim','y','explore','age'))
        j=int(key[0]);act=policy('active',t%4,used,age,places[j]!=claim);used|=act
        def sensor(sel):return np.asarray(item['sensors'][int(act[0])])[np.arange(3),sel]
        obs=advance(chan,t,key,claim,y,explore,age,act,sensor)
        old=int(obs['past'][0]);before=p.places.copy()
        if obs['apply'][0]>=0:write(old,repair(read(old),obs['msg'],obs['apply'])[0])
        prior=int(read(j).argmax());alpha=gate.update(t,y if start['arm']=='online' else np.full_like(y,-1))
        write(j,quantize(gate.combine(t,w,obs['x'],read(j),claim,alpha)))
        changed=np.flatnonzero((p.places!=before).any(1)).tolist();assert set(changed)<={keys[j],keys[old]}
        places=p.directions(keys).tolist()
        assert places==[int(read(a).argmax()) for a in range(10)]
        trace.append(dict(t=t,key=j,claim=int(claim[0]),prior=prior,places=places,changed=changed,age=bool(age[0]),
            refresh=bool(act[0]),sources=obs['sel'][0].tolist(),bits=obs['bits'][0].tolist(),feedback=int(y[0]),
            apply=int(obs['apply'][0]),weight=float(alpha[0]),row_sha=digest(p.places.tolist())))
    assert p.transitions(questions).tolist()==rules
    state={**chan.state(),**vars(gate),'used':used}
    result={**start,'t':t+1,'state':p.state(),'extra':{k:v.tolist() for k,v in state.items()}}
    return dict(snapshot=result,sha256=digest(result),trace=trace,rules=rules,initial=initial,refused=refused,
                norm=max(costs),bytes=len(encode(result)),aux_bytes=sum(v.nbytes for v in state.values()))


def score(trace,answers):
    assert len(trace)==len(answers)==T and all(sum(e['refresh'] for e in trace[j:j+4])==1 for j in range(0,T,4))
    counts=dict(current=0,wrong=0,negative=0,need=0,miss=0,damaged=0,affected=0,hit=0,late_right=0)
    for e,a in zip(trace,answers):
        k=e['key'];v=a['values'][k];pred=e['places'][k];prior=e['prior'];msg=e['claim'];valid=msg==v;need=valid and prior!=v
        for name,x in dict(current=pred==v,wrong=not valid and prior!=pred and pred==msg,negative=not valid,need=need,
            miss=need and pred!=v,damaged=prior==v and pred!=v,affected=a['affected'],hit=a['affected'] and pred==v).items():counts[name]+=int(x)
        if e['t']>=72:counts['late_right']+=sum(u==w for u,w in zip(a['values'],e['places']))
    return counts
