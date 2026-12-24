"""Counterfactual fixed-predicate sensors, independent of the Windows lab runner."""
import numpy as np
from probe1131 import N,T,LAG,generate
from measure1132 import PART,Filter
from recurrent1133 import Channel,visible,simulate,stats

CONDITIONS=('ordinary','training','inverted','coherent','independent')
RETURN=('full','sparse')
ARMS=('net','linear','no_prior','no_repair','rounded')


def worlds(i):
    rng=np.random.default_rng(113400+i)
    start=rng.integers(4,size=10);initial=start.copy();initial[0]=(start[0]+rng.integers(1,4))%4
    d=generate(400+i,start);rows=np.arange(N);t=np.arange(T)[:,None]
    current=d['truth'][t,rows,d['keys']]
    # An alternate direction differs from the true one in exactly two bits.
    alt=(current+rng.integers(1,4,size=current.shape))%4
    code=PART[4:7].T;assert np.all(code.sum(1)%2==1)
    cover=rng.random(current.shape)<3/8
    change=rng.random(current.shape)<2/3
    corr=code[alt]!=code[current]
    assert np.all(corr.sum(2)==2)
    flips={'inverted':np.repeat(change[:,:,None],3,axis=2),'coherent':corr,
           'independent':rng.random((*current.shape,3))<2/3}
    assert all(np.all((code[p]!=code[np.arange(4)!=p]).sum(1)==2) for p in range(4))
    return d,initial,current,cover,flips


def listen(scene,condition,group):
    d,initial,current,cover,flips=scene;r=np.arange(N)
    channel=Channel(N);explicit=Filter(initial,N,'fixed');items=[];pred=[]
    for t in range(T):
        key=d['keys'][t];claim=d['claim'][t];feedback=visible(d,group,t,r)
        def sensor(sel):
            raw=d['shared' if condition=='training' else 'votes'][t]
            wrong=(raw[r[:,None],sel]!=d['valid'][t,:,None])
            if condition in flips:wrong=np.where(cover[t,:,None],flips[condition][t],wrong)
            return PART[4:7].T[current[t]]^wrong
        item=channel.ask(t,key,claim,feedback,d['explore'][t],sensor)
        items.append(item)
        pos=iter(range(3))
        def same(s,q):
            j=next(pos);assert (s==item['sel'][:,j]).all() and (q==4+j).all()
            return item['bits'][:,j]
        rec=explicit.advance(t,key,claim,None if t<LAG else feedback,d['explore'][t],same)
        pred.append(np.column_stack([rec[:,0],rec[:,2],rec[:,4],explicit.belief.argmax(2)]).astype('i1'))
    return items,np.stack(pred)


def run(i,bank,tick=lambda:None):
    scene=worlds(i);traces=[];obs=[]
    for group in RETURN:
        for condition in CONDITIONS:
            tick();items,baseline=listen(scene,condition,group)
            parts=[simulate(items,scene[1],bank,'net' if k=='rounded' else k,k=='rounded') for k in ARMS]
            traces.append(np.stack(parts+[baseline]))
            obs.append(np.stack([np.column_stack((s['sel'],s['bits'])).astype('i1') for s in items]))
    return np.stack(traces),np.stack(obs)


def interval(delta):
    m=delta.mean();r=1.96*delta.std(ddof=1)/np.sqrt(len(delta))
    return [float(m-r),float(m),float(m+r)]


def report(i,a,obs):
    d,initial,current,cover,flips=worlds(i);r=np.arange(N);t=np.arange(T)[:,None]
    result={};passed=True;paired={}
    for j,group in enumerate(RETURN):
        result[group]={};delta={}
        for b,condition in enumerate(CONDITIONS):
            idx=j*len(CONDITIONS)+b;s=obs[idx,:,:,:3];bits=obs[idx,:,:,3:].astype(bool)
            assert (np.diff(np.sort(s,axis=2),axis=2)>0).all()
            wrong=bits!=PART[4:7].T[current];odd=bits.sum(2)%2==1
            base=(d['shared' if condition=='training' else 'votes']!=d['valid'][:,:,None])
            expected=np.take_along_axis(base,s,axis=2)
            if condition in flips:
                assert np.array_equal(wrong[cover],flips[condition][cover])
                expected[cover]=flips[condition][cover]
            assert np.array_equal(wrong,expected)
            if condition=='coherent':assert np.all(odd[cover]) and (wrong[cover].sum(1)==2).all()
            rows={};late={}
            for k,arm in enumerate(ARMS+('filter',)):
                tr=a[idx,k];m,late[arm]=stats(d,tr)
                right=tr[t,r,3+d['keys']]==current
                def avg(mask):return float(right[mask].mean()) if mask.any() else None
                m.update(odd=avg(odd),even=avg(~odd),shock=avg(cover) if condition in flips else None,
                         current=float(right.mean()))
                rows[arm]=m
            for k in late:rows[k]['diff']=interval(late['net']-late[k])
            delta[condition]=late['net']-late['filter']
            x=rows['net'];ok=x['late']>.90 and x['wrong']<=.05*x['negative'] and x['miss']<=.10*x['need'] and min(rows[k]['diff'][0] for k in ('filter','linear'))>0
            if condition=='coherent':passed=passed and ok
            result[group][condition]=dict(arms=rows,passed=bool(ok),impossible=float((~odd).mean()),
                flip=float(wrong.mean()),shock_flip=float(wrong[cover].mean()) if condition in flips else None,
                shock_count=int(cover.sum()) if condition in flips else None)
        paired[group]=interval(delta['inverted']-delta['coherent'])
    return dict(groups=result,paired=paired,passed=bool(passed))


