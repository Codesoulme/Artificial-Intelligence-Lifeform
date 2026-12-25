"""Fixed-lag revision. A replay consumes original observations, never a second sensor draw."""
import numpy as np
from adapt1139 import Gate,Channel,advance,policy,repair,EYE,simulate,frames,worlds,CASES,GROUPS,N,T,LAG,stats,interval

ARMS=('instant','wait','strict','replay','half')


def stepper(bank,arm,init,feed,tick=lambda:None):
    n=len(init);r=np.arange(n);mem=3*EYE[init];settled=mem.copy();chan=Channel(n);gate=Gate(n);redo=Gate(n)
    pending=[];out=[];weight=[];effort=0;space=0
    for t,(key,claim,y,explore,age,sensor) in enumerate(feed):
        if t%24==0:tick()
        if t%4==0:used=np.zeros(n,bool)
        act=policy('active',t%4,used,age,mem[r,key].argmax(1)!=claim);used|=act
        p=advance(chan,t,key,claim,y,explore,age,act,lambda sel:sensor(act,sel))
        past=p['past'];before=mem[r,past].argmax(1);msg=p['msg']
        if arm=='instant':mem[r,past]=repair(mem[r,past],msg,p['apply'])[0]
        elif t>=LAG:
            old=pending.pop(0);assert np.array_equal(old['key'],past) and np.array_equal(old['claim'],msg)
            if arm=='strict':mem[r,past]=np.where((y==1)[:,None],8*EYE[msg],mem[r,past])
            elif arm=='wait':mem[r,past]=repair(old['proposal'],msg,y)[0]
            else:
                settled[r,past]=repair(old['proposal'],msg,y)[0];mem=settled.copy()
                for h in pending:
                    j=h['key'];z=redo.combine(t,bank,h['x'],mem[r,j],h['claim'],h['alpha'])
                    h['proposal']=z;mem[r,j]=z;effort+=n
        mid=mem[r,past].argmax(1);prior=mem[r,key].argmax(1)
        alpha=gate.update(t,y if arm!='half' else np.full_like(y,-1))
        proposal=gate.combine(t,bank,p['x'],mem[r,key],claim,alpha);effort+=n
        if arm not in ('wait','strict'):mem[r,key]=proposal
        if arm!='instant':pending.append(dict(key=key,claim=claim,alpha=alpha,x=p['x'],proposal=proposal))
        assert len(pending)<=LAG
        if t==LAG:
            # Logical state sizes exclude scratch arrays. Keys and claims are also in Channel.ring.
            space=mem.nbytes+sum(a.nbytes for a in (*chan.state().values(),*vars(gate).values(),used))
            if arm=='wait':space+=LAG*proposal.nbytes
            if arm in ('replay','half'):space+=settled.nbytes+LAG*(proposal.nbytes+alpha.nbytes+p['x'].nbytes)
        out.append(np.column_stack([before,mid,prior,mem.argmax(2),act,p['sel'],p['bits']]).astype('i1'));weight.append(alpha)
    return np.stack(out),np.stack(weight),dict(pairs=effort,logical_bytes=space//n)


def counts(d,e,init,c,tr):
    k=d['keys'];v=d['truth'];r=np.arange(N);t=np.arange(T)[:,None];ans=tr[:,:,3:13]
    current=ans[t,r,k];correct=ans==v;old=np.concatenate([init[None],ans[:-1]])
    before=np.concatenate([v[:1],v[:-1]]);shift=before!=v;hurt=(old==before)&~shift&~correct
    affected=e[c]&(e['past']!=e['current']);right=current==e['current']
    changes=shift[t,r,k];true_change=changes&d['valid'];bad_claim=~d['valid']&(d['claim']!=before[t,r,k])
    # Classify each wrong address-step by the event starting its current uninterrupted error.
    running=np.zeros_like(init);dur=[];end=[]
    for j in range(T):
        stop=(running>0)&shift[j];end.append([int(((running==q)&stop).sum()) for q in (1,2,3)])
        running=np.where(shift[j],1,np.where(hurt[j],2,running));running[correct[j]]=0
        if j==0:running[(running==0)&~correct[j]]=3
        assert np.array_equal(running>0,~correct[j]);dur.append(running.copy())
    durations=np.stack(dur);censored=np.sum(end,0)+[(running==q).sum() for q in (1,2,3)]
    a=k[:-3];free=(a!=k[1:-2])&(a!=k[2:-1]);mature=tr[3:,:,1]==e['current'][:-3]
    assert np.array_equal(mature[free],(tr[3:,:,1]==v[t[2:-1],r,a])[free])
    visible=np.ones_like(free) if d.get('full',True) else d['sparse'][:-3]
    score,_=stats(d,tr[:,:,:13]);first=None
    if hurt.any():
        j,b,h=map(int,np.argwhere(hurt)[0]);first=dict(step=j,world=b,address=h,actual=int(v[j,b,h]),answer=int(ans[j,b,h]),contact=int(k[j,b]))
    score.update(current=float(right.mean()),affected=int(affected.sum()),hit=int((right&affected).sum()),
        actual_need=int(true_change.sum()),actual_miss=int((true_change&~right).sum()),actual_wrong=int((bad_claim&(current==d['claim'])).sum()),
        changed=int(shift.sum()),hurt=int(hurt.sum()),waiting=int((durations==1).sum()),damage_time=int((durations==2).sum()),
        initial_time=int((durations==3).sum()),censored=list(map(int,censored)),errors=int((~correct).sum()),
        mature=int(free.sum()),mature_right=int((mature&free).sum()),overlap=int((~free).sum()),seen=int((visible&free).sum()),
        seen_right=int((visible&free&mature).sum()),first=first)
    assert score['waiting']+score['damage_time']+score['initial_time']==score['errors']
    return score,correct.mean((0,2))


def evaluate(i,bank,tick=lambda:None,check=False):
    d,e,init=worlds(200+i);groups={};passed=True
    for g in GROUPS:
        groups[g]={}
        for c in CASES:
            scores={};acc={}
            for arm in ARMS:
                tr,a,meta=stepper(bank,arm,init,frames(d,e,g,c),tick)
                assert (tr[:,:,13].reshape(-1,4,N).sum(1)==1).all()
                if check and arm in ('instant','replay'):
                    def missing():
                        return ((k,m,np.full_like(y,-1),x,h,s) for k,m,y,x,h,s in frames(d,e,g,c))
                    if arm=='instant':
                        ref,weights=simulate(bank,'online',init,frames(d,e,g,c),tick)
                        np.testing.assert_array_equal(tr,ref);np.testing.assert_array_equal(a,weights)
                        no_label=stepper(bank,arm,init,missing(),tick)[0]
                    else:
                        np.testing.assert_array_equal(stepper(bank,arm,init,missing(),tick)[0],no_label)
                        repeated,b,_=stepper(bank,arm,init,frames(d,e,g,c,tr),tick)
                        np.testing.assert_array_equal(repeated,tr);np.testing.assert_array_equal(b,a)
                s,acc[arm]=counts({**d,'full':g=='full'},e,init,c,tr);scores[arm]={**s,**meta}
            for arm,q in scores.items():q['diff']=interval(acc['replay']-acc[arm])
            q=scores['replay'];ok=q['late']>.9 and q['hit']>.6*q['affected'] and q['wrong']<=.05*q['negative'] and q['miss']<=.1*q['need'] and min(scores[k]['diff'][0] for k in ('instant','wait','half'))>0
            groups[g][c]=dict(arms=scores,passed=bool(ok));passed=passed and ok
    return dict(groups=groups,passed=bool(passed))
