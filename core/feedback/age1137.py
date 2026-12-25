from fractions import Fraction as F
import numpy as np
from probe1131 import generate,N,T
from mix1135 import scene,collect
from recurrent1133 import EYE,PART,repair,model,stats
from shift1134 import interval

CASES=('delay','on_change')
GROUPS=('full','sparse')
ARMS=('none','mask','clock','conflict','age','active','active_mask','all')


def ambiguity():
    rows=[]
    for old in range(4):
        code=PART[4:7,old].astype(int).tolist()
        for msg in range(4):
            mass=[F(0) if v==old else F(1,3)*(F(1,2) if v==msg else F(1,6)) for v in range(4)]
            rows.append(dict(old=old,bits=code,claim=msg,joint=[str(a) for a in mass],best=str(max(mass))))
    for v in range(4):
        a=rows[4*v:4*v+4];assert sum(F(row['best']) for row in a)==F(5,9)
        assert sum(F(p) for row in a for p in row['joint'])==1
    return dict(bound='5/9',cases=rows)


def data_for(i):
    rng=np.random.default_rng(113580+i);orig=rng.integers(4,size=10);initial=orig.copy();initial[0]=(initial[0]+rng.integers(1,4))%4
    d=generate(600+i,orig);env=scene(d,113590+i)
    return d,env,initial


def policy(arm,phase,used,age,conflict):
    if arm in ('none','mask'):return np.zeros_like(age)
    if arm=='all':return np.ones_like(age)
    eligible={'clock':phase==0,'conflict':conflict,'age':age,'active':age&conflict,'active_mask':age&conflict}[arm]
    return (~used)&(eligible|(phase==3))


def trace_for(w,items,initial,age,flips,arm):
    r=np.arange(N);mem=np.broadcast_to(3*EYE[initial],(N,10,4)).copy();out=[]
    for t,e in enumerate(items):
        if t%4==0:used=np.zeros(N,bool)
        key=e['key'];past=e['past'];before=mem[r,past].argmax(1)
        mem[r,past]=repair(mem[r,past],e['msg'],e['apply'])[0]
        mid=mem[r,past].argmax(1);prior=mem[r,key].argmax(1)
        act=policy(arm,t%4,used,age[t],prior!=e['claim']);used|=act
        x=e['x'].copy();mult=1-2*(act[:,None]&flips[t]).astype(float)
        if arm in ('mask','active_mask'):mult[age[t]&~act]=0
        x[:,:,2:5]*=mult[:,None];x[:,:,5:]*=mult[:,None]
        mem[r,key]=model(w,x,mem[r,key])[0]
        out.append(np.column_stack([before,mid,prior,mem.argmax(2),act]).astype('i1'))
    return np.stack(out)


def run(i,weights,tick=lambda:None,check=False):
    d,env,init=data_for(i);r=np.arange(N);t=np.arange(T)[:,None];out={};ok=True;traces=[]
    for g in GROUPS:
        out[g]={}
        for case in CASES:
            tick();items,_=collect(d,env,case,g);age=env[case];aff=age&(env['past']!=env['current'])
            changes=PART[4:7].T[env['past']]!=PART[4:7].T[env['current']]
            flips=changes&age[:,:,None]
            assert np.array_equal(flips.sum(2),2*aff)
            if check:
                sel=np.stack([e['sel'] for e in items]);raw=np.stack([e['bits'] for e in items])
                err=np.take_along_axis(d['votes']!=d['valid'][:,:,None],sel,axis=2)
                assert np.array_equal(raw^flips,PART[4:7].T[env['current']]^err)
            results={};ratios={};last={}
            for arm in ARMS+('linear','linear_active'):
                tick();linear=arm.startswith('linear');name=('none' if arm=='linear' else 'active') if linear else arm
                tr=trace_for(weights['linear_mix' if linear else 'mixed'],items,init,age,flips,name)
                if check:
                    actions=tr[:,:,-1].reshape(-1,4,N).sum(1)
                    assert np.all(actions==(0 if name in ('none','mask') else 4 if name=='all' else 1))
                    alt=flips.copy();alt[tr[:,:,-1]==0]^=True
                    assert np.array_equal(tr,trace_for(weights['linear_mix' if linear else 'mixed'],items,init,age,alt,name))
                m,last[arm]=stats(d,tr[:,:,:-1]);pred=tr[t,r,3+d['keys']];right=pred==env['current'];fresh=tr[:,:,-1].astype(bool)
                ratios[arm]=(aff&right).sum(0)/np.maximum(aff.sum(0),1)
                assert aff.sum(0).min()>0
                m.update(affected=int(aff.sum()),hit=int((aff&right).sum()),old=int((aff&(pred==env['past'])).sum()),
                         current=float(right.mean()),refresh=int(fresh.sum()),useful=int((aff&fresh).sum()),
                         fresh_correct=int((aff&fresh&right).sum()),aged=int(age.sum()))
                results[arm]=m;traces.append(tr)
            for arm in results:
                results[arm]['paired_hit']=interval(ratios['active']-ratios[arm]);results[arm]['paired_late']=interval(last['active']-last[arm])
            q=results['active'];passed=q['late']>.9 and q['wrong']<=.05*q['negative'] and q['miss']<=.10*q['need'] and q['hit']>.6*q['affected'] and results['clock']['paired_hit'][0]>0
            ok=ok and passed;out[g][case]=dict(arms=results,passed=bool(passed))
    return dict(groups=out,passed=bool(ok)),np.stack(traces)
