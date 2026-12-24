from functools import lru_cache
import numpy as np
GROUPS=('point','all','shift','first','second','union','intersection','random')
METHODS=('impact','balance','equal','direct')

def functions():
    code=np.arange(8);bits=(np.arange(256)[:,None]>>code)&1
    le=(code[:,None]&code[None,:])==code[:,None]
    valid=np.all((bits[:,:,None]<=bits[:,None,:])|~le,axis=(1,2))&(bits[:,7]==1)
    f=bits[valid].astype(bool);assert f.shape==(19,8)
    return f

def properties(d):
    x=d['x'];a=d['a'];code=(x==x[np.arange(len(x)),a][:,None,:])@np.array([4,2,1]);assert np.all((code==7).sum(1)==1)
    return code

def depth(bank):
    @lru_cache(None)
    def solve(indices):
        if len(indices)==1:return 0
        subset=bank[list(indices)];best=len(indices)
        for col in np.unique(subset,axis=1).T:
            if col.all() or not col.any():continue
            left=tuple(i for i,flag in zip(indices,col) if flag);right=tuple(i for i,flag in zip(indices,col) if not flag)
            best=min(best,1+max(solve(left),solve(right)))
        return best
    return solve(tuple(range(len(bank))))

def policy(bank,code,a,answer,method,seed):
    rng=np.random.default_rng(seed);known=np.zeros(len(code),bool);known[a]=True;value=known.copy();candidates=bank
    states=[];order=[]
    for t in range(7):
        if method in ('direct','equal') or not len(candidates):
            yes=value.copy();pending=~known;gain=pending.astype(float)
            if method=='equal':
                for k in np.unique(code):
                    same=code==k;have=same&known
                    if have.any():yes[same]=value[have][0];pending[same]=False
                    gain[same]=int(same.sum()) if not have.any() else 0
        else:
            yes=candidates.all(0);pending=candidates.any(0)&~yes
            count=candidates.sum(0);gain=count*(len(candidates)-count)
            if method=='impact' and pending.any():
                gain=np.zeros(len(code),float)
                for j in np.flatnonzero(pending):
                    for f in (candidates[:,j],~candidates[:,j]):
                        v=candidates[f];resolved=(v.all(0)|~v.any(0))&pending
                        gain[j]+=f.sum()*resolved.sum()
        states.append(np.stack([yes,pending,known.copy()]))
        if t==6:break
        if not pending.any():order.append(-1);continue
        choices=np.flatnonzero((gain==gain[pending].max())&pending);j=int(rng.choice(choices));assert not known[j]
        known[j]=True;value[j]=answer(j);candidates=candidates[candidates[:,j]==value[j]];order.append(j)
    return np.stack(states),np.array(order)

def simulate(d,truth,i,tick):
    code=properties(d);f=functions();out={};seeds=112500+100*i+np.arange(len(code))
    for method in METHODS:
        states=[];orders=[]
        for y in truth:
            tick();w=[];o=[]
            for j,c in enumerate(code):
                bank=np.unique(f[:,c],axis=0);s,p=policy(bank,c,d['a'][j],lambda k:y[j,k],method,seeds[j]);w.append(s);o.append(p)
            states.append(np.stack(w));orders.append(np.stack(o))
        out[method]=np.stack(states);out[method+'order']=np.stack(orders)
    return out

def audit_all(d,i,tick):
    code=properties(d);f=functions();rows=[]
    for j,c in enumerate(code):
        tick();a=d['a'][j];bank=np.unique(f[:,c],axis=0);need=depth(bank);times=[]
        for target in bank:
            states,order=policy(bank,c,a,lambda k:target[k],'impact',112500+100*i+j)
            for yes,pending,known in states:
                assert np.all(yes<=target) and np.all((yes|pending)>=target) and not np.any(pending&known)
            assert not states[-1,1].any() and np.array_equal(states[-1,0],target)
            times.append((order>=0).sum())
        rows.append([len(np.unique(c)),len(bank),need,max(times),sum(times),sum(v<=3 for v in times)])
    return np.array(rows)

def stats(d,truth,res,allrows):
    code=properties(d);report={};passed=True
    def rate(v,m):return float(v[m].mean()) if m.any() else None
    for g,name in enumerate(GROUPS):
        y=truth[g];minimum=0
        for c,target in zip(code,y):
            for k in np.unique(c):
                s=target[c==k];minimum+=min(int(s.sum()),int((~s).sum()))
        info=dict(min_errors=minimum)
        for method in METHODS:
            curve=[]
            for t in range(7):
                yes,pending,seen=res[method][g,:,t].transpose(1,0,2)
                assert np.array_equal(yes[seen],y[seen]);assert not (yes&pending).any()
                row=dict(requests=float(seen.sum(1).mean()-1),coverage=rate(yes,y),spill=rate(yes,~y),pending=int(pending.sum()),unasked=rate(yes,y&~seen),unasked_count=int((y&~seen).sum()),complete=int(np.all((yes==y)&~pending,axis=1).sum()),wrong=int(((yes!=y)&~pending).sum()))
                curve.append(row)
            info[method]=curve
        m=info['impact'][3]
        if g<7:passed=passed and m['coverage']>=.9 and (m['spill'] is None or m['spill']<.05) and m['pending']<.1*y.size
        report[name]=info
    return dict(passed=bool(passed),complete=bool(all(report[k]['impact'][6]['complete']==24 for k in GROUPS[:7])),max_depth=int(allrows[:,2].max()),depths=np.bincount(allrows[:,2]).tolist(),max_asked=int(allrows[:,3].max()),total=int(allrows[:,1].sum()),within3=int(allrows[:,5].sum()),results=report)
