"""Predict a joint distribution from observed histories without changing the inquiry policy."""
import argparse,random,subprocess,sys,hashlib
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'miss_1193'
sys.path.append(str(PREV))
import run1193 as old
from run1193 import load,dump,digest,encode,BASE,NOVEL,NEW,EXTRA,INDICES,SIZES,Y,FROZEN,scene as legacy

CROSS=('common','complement','reverse','commonSwap')
GROUPS=dict(old.GROUPS,cross=CROSS)
ARMS=old.ARMS+CROSS
LIVES=('partial','commonSwap','drift','twice')
STAGES=['fit',*GROUPS]+[s+str(i) for i in range(4) for s in ('life','resume')]+['audit']
METHODS=('full','current','noSource','noPair','reset','noWait','cautious','count','pause','previous','previousNet')
RATES=np.array([1.,.65]);W=np.column_stack([2*Y-1,(2*Y[:,0]-1)*(2*Y[:,1]-1)])


def guard(out):
    old.guard(out)
    if (HERE/'STOP').exists():raise SystemExit('STOP')


def scene(seed,arm):
    if arm not in CROSS:return legacy(seed,arm)
    order=random.Random(seed+19000000).sample(range(4),4)
    public=random.Random(seed+20000000);noise=random.Random(seed+21000000);rows=[]
    for t in range(16):
        pair=public.sample(range(4),2);tie=public.randrange(2);u=noise.random()
        high=order[2:] if arm=='commonSwap' and t>=8 else order[:2]
        v=1-u if arm=='complement' or (arm=='reverse' and t>=8) else u
        truth=[int(r<(.8 if s in high else .2)) for r,s in zip((u,v),pair)]
        rows.append([pair,tie,truth])
    return rows


def memory(pairs,receipts):
    # Last slot is the observed parity of pairs. Unknowns never update a statistic.
    n=len(pairs);idx=np.arange(n);state=np.zeros((n,5,2,2));history=[]
    for t in range(16):
        history.append(state.copy());state*=RATES[:,None]
        a,b=receipts[:,t].T
        for j,v in enumerate((a,b)):
            loc=v>=0;state[idx[loc],pairs[loc,t,j]]+=np.column_stack((2*v[loc]-1,np.ones(loc.sum())))[:,None,:]
        loc=(a>=0)&(b>=0)
        state[loc,4]+=np.column_stack((np.where(a[loc]==b[loc],1,-1),np.ones(loc.sum())))[:,None,:]
    return np.stack(history,1).reshape(-1,5,2,2)


def features(pairs,states):
    normalized=states/(1+states[:,:,:,1:]);n=len(states);idx=np.arange(n)
    left,right=[normalized[idx,k].reshape(n,4) for k in pairs.reshape(-1,2).T]
    pool=np.abs(normalized[:,:4]).mean(1).reshape(n,4)
    rel=normalized[:,4].reshape(n,4)
    return np.stack([np.column_stack((l,r,pool,rel)) for l,r in ((left,right),(right,left))],axis=1)


def mask(method):
    return np.array([float(method!='noSource')]*12+[float(method!='noPair')]*4)


def forward(f,params,labels=None):
    u,b,v,c=params;n=len(f);a=f.reshape(-1,16);h=np.tanh(a@u+b);z=(h@v+c).reshape(n,2,2)
    logit=np.column_stack((z[:,:,0],z[:,:,1].mean(1)))@W.T
    prob=np.exp(logit-logit.max(1,keepdims=True));prob/=prob.sum(1,keepdims=True)
    if labels is None:return prob
    loss=float(-np.log(prob[np.arange(n),labels]).mean())
    prob[np.arange(n),labels]-=1
    g=prob@W/n;dz=np.stack((g[:,:2],np.repeat(.5*g[:,2:],2,axis=1)),axis=2).reshape(-1,2)
    dh=(dz@v.T)*(1-h*h)
    return loss,[a.T@dh,dh.sum(0),h.T@dz,dz.sum(0)]


def train(out,f,y,method,pilot):
    rng=np.random.default_rng(1194);f=f*mask(method)
    params=[rng.normal(0,.25,(16,24)),np.zeros(24),rng.normal(0,.1,(24,2)),np.zeros(2)]
    # Central differences on a small fixed minibatch include all four parameter blocks.
    tiny=f[:64];targets=y[:64];_,grad=forward(tiny,params,targets);errors=[]
    for p,g in zip(params,grad):
        i=np.abs(g).argmax();orig=p.flat[i];loss=[]
        for shift in (1e-5,-1e-5):
            p.flat[i]=orig+shift;loss.append(forward(tiny,params,targets)[0])
        p.flat[i]=orig;errors.append(abs((loss[0]-loss[1])/2e-5-g.flat[i]))
    assert max(errors)<1e-7
    m=[np.zeros_like(p) for p in params];v=[p.copy() for p in m];step=0;curve=[]
    for epoch in range(2 if pilot else 16):
        guard(out);losses=[]
        for ix in rng.permutation(len(f)).reshape(-1,512):
            loss,gs=forward(f[ix],params,y[ix]);step+=1;losses.append(loss)
            for p,a,d,g in zip(params,m,v,gs,strict=True):
                a*=.9;a+=.1*g;d*=.999;d+=.001*g*g
                p-=.005*(a/(1-.9**step))/(np.sqrt(d/(1-.999**step))+1e-8)
        curve.append(float(np.mean(losses)))
    print(method,step,curve[0],curve[-1],flush=True)
    return dict(params=[p.tolist() for p in params],loss=curve,gradientErrors=errors)


def training_rows(pilot):
    rows=[]
    for i in range(32 if pilot else 2048):
        arm=('stable','partial','independent','swap','same','opposite','noisySame' if i//8%2==0 else 'noisyOpp','iid')[i%8]
        rows.append(scene(263000+i,arm))
    return rows


def inputs(rows):
    return np.array([[step[0] for step in rw] for rw in rows]),np.array([[step[2] for step in rw] for rw in rows])


def fit(out,pilot):
    rows=training_rows(pilot);pairs,targets=inputs(rows)
    log=old.simulate(rows,old.old.parameters(FROZEN.parent),'adaptive')
    seen=log[:,:,3:];assert ((seen>=0).sum((1,2))==16).all()
    f=features(pairs,memory(pairs,seen));y=targets.reshape(-1,2)@[2,1]
    models={name:train(out,f,y,name,pilot) for name in ('full','noSource','noPair')}
    dump(out/'fit.json.gz',dict(pilot=pilot,models=models,seen=seen.tolist(),targets=targets.tolist(),features=hashlib.sha256(f.tobytes()).hexdigest()))


def model(out):
    return dict(selector=load(FROZEN)['history'][-1],weights=load(out/'fit.json.gz')['models']['full']['params'])


def decision(log,joint,method='full'):
    result=log.copy().reshape(-1,5);k=result[:,0];threshold=.15 if method=='cautious' else .25
    p=joint@Y;z=joint[:,3];result[:,1]=0
    result[:,2]=(k==0)*((p>threshold+1e-12)@[1,2])
    for j in (0,1):
        loc=k==1+j;q=p[:,1-j];a=p[:,j]
        later=np.minimum(q-z,threshold*(1-a))+np.minimum(z,threshold*a)+.01
        wait=(later<np.minimum(q,threshold)-1e-12)&(method!='noWait')
        after=np.where(result[:,3+j]==1,z/a,(q-z)/(1-a))
        result[loc,1]=wait[loc];result[loc,2]=(2-j)*(np.where(wait,after,q)[loc]>threshold+1e-12)
    return result.reshape(log.shape)


def predict(pairs,states,weights,name='full'):
    f=features(pairs,states)*mask(name)
    return forward(f,[np.array(v) for v in weights[name]['params']])


def experiment(out,arms,seeds):
    models=load(out/'fit.json.gz')['models'];prior=old.old.parameters(FROZEN.parent);result={}
    for arm in arms:
        guard(out);rows=[scene(seed,arm) for seed in seeds];pairs,truth=inputs(rows)
        cur,prev=[old.simulate(rows,prior,m) for m in ('adaptive','old')]
        assert np.array_equal(cur,old.simulate(rows,prior,'adaptive',blind=cur))
        assert np.array_equal(prev,old.simulate(rows,prior,'old',blind=prev))
        state,other=[memory(pairs,log[:,:,3:]) for log in (cur,prev)]
        p=predict(pairs,state,models);q=predict(pairs,other,models)
        data={'current':cur,'previous':prev,'previousNet':decision(prev,q)}
        for m in ('full','noWait','cautious'):data[m]=decision(cur,p,m)
        for m in ('noSource','noPair'):data[m]=decision(cur,predict(pairs,state,models,m))
        data['reset']=decision(cur,predict(pairs,np.zeros_like(state),models))
        for m in ('count','pause'):data[m]=old.counts(rows,cur[:,:,0],m)
        hybrid=[]
        for src,rel in ((state,other),(other,state)):
            mixed=np.concatenate((src[:,:4],rel[:,4:]),axis=1)
            hybrid.append(decision(cur,predict(pairs,mixed,models))[:,:,1:3].tolist())
        assert set(data)==set(METHODS)
        result[arm]=dict(log={k:v.tolist() for k,v in data.items()},hybrid=hybrid,
                         prob=np.round(p*1e9).astype(int).reshape(len(rows),16,4).tolist())
        print(arm,len(rows),flush=True)
    return result


def run(out,stage,pilot):
    guard(out);out.mkdir(exist_ok=True,parents=True)
    seeds=[265999] if pilot else list(range(266000,266128))
    if stage=='fit':fit(out,pilot)
    elif stage in GROUPS:dump(out/(stage+'.json.gz'),experiment(out,GROUPS[stage],seeds))
    elif stage=='audit':
        from verify1194 import verify
        verify(out,seeds,pilot)
    else:
        from lives1194 import batch
        batch(out,stage,seeds)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser();cli.add_argument('out',type=Path);cli.add_argument('--pilot',action='store_true');cli.add_argument('--stage',choices=STAGES);args=cli.parse_args()
    if args.stage:run(args.out,args.stage,args.pilot)
    else:
        if args.out.exists():raise FileExistsError(args.out)
        for stage in STAGES:
            if args.pilot and stage[-1] in '123':continue
            subprocess.run([sys.executable,'-B',__file__,str(args.out),'--stage',stage]+(['--pilot'] if args.pilot else []),check=True)
