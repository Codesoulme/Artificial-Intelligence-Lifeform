import numpy as np
from joint416 import combined,single,features,core,edit,model,initial,net,proposal,decode,constrained,admissible,readback
SCALES=(.85,.65,.45,.35,.25,.15,.08,.04,.02)


def variants(p,h,lo,labels):
    h=h.astype(float);base=p['m2.F2'].astype(float);old=lo.astype(float);v=net.direction(net.Tensor(p['m2.values'][1:5])).v.astype(float);assert v.shape[0]==4
    for alpha in SCALES:yield (base+alpha*(old-base)).astype('f')
    for target in (np.zeros_like(v[0]),):
        residual=np.where((labels<0)[:,:,None],target,v[labels.clip(0)])-h@old
        for reg in (.03,.3,3.):
            inc=h.transpose(0,2,1)@np.linalg.solve(h@h.transpose(0,2,1)+reg*np.eye(16),residual)
            for alpha in (.5,1.):
                delta=old-base+alpha*inc;yield (base+delta*min(1.,3.59999/max(float(np.linalg.norm(delta)),1.e-12))).astype('f')


def options(p,h,q,lo,hi,labels,scores,tick):
    trial=None;norms=[];valid=[];picked=[];estimates=[];sizes=[];original=[lo,single(p,h,lo,labels,scores),combined(p,h,lo,labels)]
    for j,lower in enumerate(original+list(variants(p,h,lo,labels))):
        tick();f=edit.features(p,lower,q,tick);high,est,ok,norm=constrained(p,f,hi,labels,tick);use=bool(ok[0] and admissible(est,labels)[0]);norms.append(float(norm[0]));valid.append(bool(ok[0]));picked.append(use);estimates.append(est[0].tolist());sizes.append([float(np.linalg.norm(a.astype(float)-p[b])) for a,b in ((lower,'m2.F2'),(high,'m4.F2'))]);assert max(sizes[-1])<3.6001
        if j>=3 and use and trial is None:trial=(lower,high,est,f,j-3)
    return trial,dict(anchor=norms,valid=valid,accepted=picked,scores=estimates,norm=sizes)


def update(i,src,steps,tick):
    p,_,form=core.model(i);q=edit.unpack(initial(i)['roster'],form);h=model.activation(p,q,tick)
    lo=src['lo'].copy();hi=src['hi'].copy();assert len(lo)==len(hi)==64
    bank=edit.features(p,lo,q[np.arange(64)%16],tick);z=edit.scores(p,bank,hi)
    result={'lo':[],'hi':[]};track={'z':[z.copy()],'commit':[],'options':[],'usable':[],'probes':[],'route':[]};ids=np.arange(64)[:,None];addr=np.tile(steps['addr'],(4,1))
    extras=[]
    for t,target in enumerate(steps['wanted']):
        tick();goal=decode(z);goal[ids,addr]=target.reshape(64,8);active=np.flatnonzero((goal!=decode(z)).any(1));route=np.full(64,-2,int);route[active]=-1
        available=np.zeros((5,64),bool);passed=np.zeros_like(available);probes=np.zeros((5,64,16,4),dtype=z.dtype)
        for j in range(0,len(active),16):
            tick();r=active[j:j+16];ff=tuple(v[r] for v in bank);a,b,ok,_,_=proposal(p,ff,hi[r],goal[r],tick);probes[0,r]=b;available[0,r]=True;passed[0,r]=ok
            use=r[ok];route[use]=0;z[use]=b[ok];hi[use]=a[ok];left=r[~ok];first=a[~ok];scores=b[~ok]
            for branch in (1,2):
                if not len(left):break
                ff=tuple(v[left] for v in bank)
                if branch==1:
                    trial,est,yes,_,_=proposal(p,ff,first,goal[left],tick);valid=np.ones_like(yes)
                else:
                    trial,est,valid,_=constrained(p,ff,first,goal[left],tick);yes=valid&admissible(est,goal[left])
                available[branch,left]=valid;passed[branch,left]=yes;probes[branch,left]=est;use=left[yes];route[use]=branch;hi[use]=trial[yes];z[use]=est[yes];left,first,scores=left[~yes],first[~yes],scores[~yes]
            if not len(left):continue
            person=left%16;label=goal[left];original=lo[left].copy();x=h[person]
            for branch,lower in ((3,single(p,x,original,label,scores)),(4,combined(p,x,original,label))):
                tick();ff=edit.features(p,lower,q[person],tick);trial,est,valid,_=constrained(p,ff,first,label,tick);yes=valid&admissible(est,label)
                available[branch,left]=valid;passed[branch,left]=yes;probes[branch,left]=est;take=yes&(route[left]<0);use=left[take];route[use]=branch;lo[use]=lower[take];hi[use]=trial[take];z[use]=est[take]
                for v,new in zip(bank,ff):v[use]=new[take]
            unresolved=left[route[left]<0]
            for k in unresolved:
                tick();who=k%16;label=goal[k:k+1];ix=np.flatnonzero(left==k)[0];ref=first[ix:ix+1];seed=lo[k:k+1];act=h[who:who+1];sel=q[who:who+1]
                trial,detail=options(p,act,sel,seed,ref,label,scores[ix:ix+1],tick);extras.append(dict(t=t,k=int(k),**detail))
                if trial is not None:
                    lower,high,est,ff,jj=trial;route[k]=5+jj;z[k]=est[0];lo[k]=lower[0];hi[k]=high[0]
                    for v,new in zip(bank,ff):v[k]=new[0]
        for layer,base in ((lo,'m2.F2'),(hi,'m4.F2')):assert np.linalg.norm(layer.astype(float)-p[base],axis=(1,2)).max()<3.6001
        commit=route>=0;eq=decode(z)==goal;assert eq[commit].all();assert np.array_equal(z[~commit],track['z'][-1][~commit]);result['lo'].append(lo.copy());result['hi'].append(hi.copy());track['z'].append(z.copy());track['commit'].append(commit);track['options'].append(passed);track['usable'].append(available);track['probes'].append(probes);track['route'].append(route)
    return tuple({k:np.stack(v) for k,v in group.items()} for group in (result,track))+(extras,)






