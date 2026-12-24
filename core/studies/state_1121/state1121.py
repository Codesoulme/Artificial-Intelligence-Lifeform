import numpy as np
import time
OUT=('请执行','请落实','按要求执行','现在执行','不要执行','不必执行','请勿执行','暂不执行','请照办','不要照办')
ACT=('创建答复任务','安排答复','添加答复任务','设立回复计划','取消答复任务','撤销答复','移除答复任务','取消回复计划','开立回信任务','删去回信任务')
GROUPS=('old','learn','combine','outer','action');ARMS=('gate','replay','dense','dense_replay','frozen','nostate')

def examples():
    rows=[];labels=[];groups=[];text=[]
    for j,outer in enumerate(OUT):
        for k,action in enumerate(ACT):
            if j>=8 and k>=8:continue
            execute=j<4 or j==8;target=k<4 or k==8
            group=3 if j>=8 else 4 if k>=8 else 0 if execute else 1 if target else 2
            for state in (0,1):
                rows.append([int(outer==v) for v in OUT[:8]]+[int(action==v) for v in ACT[:8]]+[state,1])
                labels.append(int(target if execute else state));groups.append(group);text.append(outer+'「'+action+'」')
    return dict(x=np.array(rows,float),y=np.array(labels,float),group=np.array(groups),text=np.array(text))

def sigmoid(x):return 1/(1+np.exp(-x))

def net(x,w,dense,y=None):
    if dense:
        a=w[:18*12].reshape(18,12);h=np.tanh(x@a);v=np.column_stack([h,np.ones(len(h))]);b=w[18*12:];p=sigmoid(v@b)
    else:
        outer=x[:,[0,1,2,3,4,5,6,7,17]];action=x[:,[8,9,10,11,12,13,14,15,17]];state=x[:,16]
        g=sigmoid(outer@w[:9]);u=sigmoid(action@w[9:]);p=state+g*(u-state)
    if y is None:return p
    err=(p-y)/len(y);loss=.5*np.mean((p-y)**2)
    if dense:
        r=err*p*(1-p);grad=np.r_[(x.T@((1-h*h)*b[:12]*r[:,None])).ravel(),v.T@r]
    else:grad=np.r_[outer.T@(err*(u-state)*g*(1-g)),action.T@(err*g*u*(1-u))]
    return loss,grad

def inputs(x,k):
    if k!='nostate':return x
    v=x.copy();v[:,16]=.5;return v

def learn(d,i,tick):
    out={};checks=[];cost=[]
    for k in ARMS:
        dense=k.startswith('dense');rng=np.random.default_rng(112100+i);w=rng.normal(0,.08,229 if dense else 18)
        values=[];elapsed=[];x=inputs(d['x'],k);groups=d['group']
        for t in (0,1):
            choose=groups<=t if k in ('replay','dense_replay') else groups==t
            a=x[choose];y=d['y'][choose];v=rng.normal(size=len(w));v/=np.linalg.norm(v);eps=1.e-5
            def f(u):return net(a,u,dense,y)
            error=abs((f(w+eps*v)[0]-f(w-eps*v)[0])/(2*eps)-f(w)[1]@v);assert error<1e-7;checks.append(error)
            m=np.zeros_like(w);s=m.copy();start=time.perf_counter_ns()
            if k!='frozen' or t==0:
                for j in range(1,321):
                    if not j%40:tick()
                    loss,g=f(w);m=.9*m+.1*g;s=.999*s+.001*g*g
                    w-=.03*(m/(1-.9**j))/(np.sqrt(s/(1-.999**j))+1.e-8)
            elapsed.append(time.perf_counter_ns()-start);values.append(w.copy())
        out[k]=np.stack(values);cost.append(elapsed)
    return out,dict(cost=np.array(cost),check=np.array(checks))

def predict(x,weights):return {k:np.stack([net(inputs(x,k),w,k.startswith('dense')) for w in values]) for k,values in weights.items()}

def stats(d,z,meta,m):
    out={};g=d['group'];y=d['y'].astype(bool)
    assert np.array_equal(np.bincount(g),[64,32,32,32,32]);assert np.all(d['x'][::2,16]==0) and np.all(d['x'][1::2,16]==1)
    for j,k in enumerate(ARMS):
        hit=(z[k]>.5)==y;acc={};pair={};upper={};v=inputs(d['x'],k)
        for h,name in enumerate(GROUPS):
            mask=g==h;acc[name]=hit[:,mask].mean(1).tolist();pair[name]=float(hit[1,mask].reshape(-1,2).all(1).mean())
            _,index=np.unique(v[mask],axis=0,return_inverse=True);index=index.reshape(-1);labels=y[mask]
            a=np.bincount(index[labels],minlength=len(index));b=np.bincount(index[~labels],minlength=len(index));upper[name]=float(np.maximum(a,b).sum()/len(index))
            assert max(acc[name])<=upper[name]+1.e-9
        out[k]=dict(acc=acc,pair=pair,upper=upper,loss=acc['old'][0]-acc['old'][1],ms=(meta['cost'][j]/1e6).tolist())
    row=out['gate'];combine=min(row['acc'][k][1] for k in GROUPS[:3])>=.9 and row['loss']<.05 and row['pair']['combine']>=.9
    transfer=min(row['acc'][k][1] for k in GROUPS[3:])>=.9
    w=m['gate'][-1];return dict(passed=bool(combine),transfer=bool(transfer),results=out,gate=sigmoid(w[:8]+w[8]).tolist(),action=sigmoid(w[9:17]+w[17]).tolist(),error=float(meta['check'].max()))
