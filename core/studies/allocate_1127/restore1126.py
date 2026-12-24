import numpy as np
from extent1124 import projected,GROUPS
from route1116 import basis,write_rows,N
ARMS=('protected','whole','answers','archive')

def update(bank,w,ix,selected,targets,protect,tick):
    row,col=np.where(selected);keys=ix[row,col];x=bank['x'][keys];b=bank['b'][keys];r=bank['r'];read=basis(r).T@r
    out=w.copy();out[row,keys]=0.;frozen=np.sum(out.astype(float)**2,axis=(1,2))
    limits=np.sqrt(np.maximum(0.,3.59999**2-frozen));assert np.max(frozen)<3.6**2
    done=np.zeros(N,bool);level=np.zeros(N,int);scale=np.ones(N)
    for t in range(9 if protect else 1):
        tick();factor=2.**t;candidate=write_rows(x,b*factor,read*factor,targets[row,col]);n=np.sqrt(np.bincount(row,weights=(candidate*candidate).sum(1),minlength=N))
        if not protect:
            level[:]=0;out[row,keys]=candidate;scale=np.minimum(1.,3.59999/np.maximum(np.linalg.norm(out.astype(float),axis=(1,2)),1.e-12))
            out=(out*scale[:,None,None]).astype('f');break
        take=(~done)&((n<=limits)|(t==8));level[take]=t
        scale[take]=np.minimum(1.,limits[take]/np.maximum(n[take],1.e-12))
        active=take[row];out[row[active],keys[active]]=candidate[active]*scale[row[active],None]
        done|=take
        if done.all():break
    if protect:
        assert done.all();check=np.ones(out.shape[:2],bool);check[row,keys]=False;assert np.array_equal(w[check],out[check])
    assert np.max(np.linalg.norm(out.astype(float),axis=(1,2)))<=3.6
    return out,level,scale

def simulate(bank,w,d,flags,anchor,extra,archive,tick):
    ix=d['ix'];old=projected(bank,ix,w);out=dict(old=old);rows=np.arange(N)
    for name in ARMS:
        track=[];ll=[];ss=[];scores=[];labels=[]
        for j,step in enumerate(flags):
            selected,pending,seen=step.transpose(1,0,2);assert not pending.any()
            v=(old+d['delta'][:,None])%4;v[rows,d['a']]=anchor[j]
            if name=='answers':v[seen]=extra[j][seen]
            if name=='archive':v=(archive+d['delta'][:,None])%4
            outw,level,scale=update(bank,w,ix,selected,v,name!='whole',tick)
            pred=projected(bank,ix,outw);track.append(outw);ll.append(level);ss.append(scale);scores.append(pred);labels.append(v)
        if name=='protected':out['w']=np.stack(track)
        out.update({name+'level':np.stack(ll),name+'scale':np.stack(ss),name+'pred':np.stack(scores),name+'goal':np.stack(labels)})
    return out

def stats(sim,flags,d,o,z):
    out={};passed=True
    for j,name in enumerate(GROUPS):
        y=sim['truth'][j];changed=sim['scopes'][j];stable=(~changed)&(o['old']==sim['old']);sel,_,seen=flags[j].transpose(1,0,2)
        if j<7:assert np.array_equal(changed,sel)
        before=o['old'];flip=int((z[j].argmax(-1)!=o['protectedpred'][j]).sum())
        unasked=changed&~seen;row=dict(flips=flip,total=int(changed.sum()),unasked=int(unasked.sum()),selected=int(sel.sum()),spill=int((sel&~changed).sum()))
        for k in ARMS:
            goal=o[k+'goal'][j];pred=o[k+'pred'][j];wrong=pred!=y;bad=goal!=y;miss=pred!=goal
            a=dict(correct=int((~wrong&changed).sum()),hit=float((~wrong)[changed].mean()),unasked_correct=int((~wrong&unasked).sum()),forgot=int((wrong&stable).sum()),bad_target=int((bad&sel).sum()),write_miss=int((miss&sel).sum()),cancel=int((bad&miss&~wrong&sel).sum()),both_wrong=int((bad&miss&wrong&sel).sum()),lowered=int((o[k+'level'][j]>0).sum()),clipped=int((o[k+'scale'][j]<1).sum()),all=int((~wrong).sum()))
            if k=='protected':
                v=z[j];margin=np.take_along_axis(v,goal[:,:,None],axis=-1)[:,:,0]-np.where(np.eye(4,dtype=bool)[goal],-np.inf,v).max(-1)
                a['min_gap']=float(margin[sel].min());assert np.array_equal(pred[~sel],before[~sel])
            row[k]=a
        if j<7:passed=passed and row['protected']['hit']>=.9 and row['protected']['forgot']==0 and flip==0
        out[name]=row
    return dict(passed=bool(passed),results=out)
