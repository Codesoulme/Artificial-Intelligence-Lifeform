"""Learn the value of remaining checks in a block using only observed receipts."""
import argparse,random,sys,subprocess
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'renew_1195'
sys.path.append(str(PREV))
import run1195 as prev
from run1195 import (load,dump,encode,digest,FROZEN,NETWORK,select,STAGES,ARMS,GROUPS,LIVES,
                     CHANGED,UNCHANGED,RENEW,boundary,scene,inputs,decision,INDICES,Y,SIZES)
METHODS=('full','raw','matchedOld','pause','fixed','plainFixed','shift','random','greedy','single','renew','current','net')
TRAIN=('stable','partial','independent','swap','same','opposite','noisySame','noisyOpp','iid','change','noiseBrief','drop')
ORDER=np.array([1,2,0])
FEATURES=('bias','time','age','source','relation','contrast','selected','other','skip','single','double','gap')


def guard(out):
    prev.guard(out)
    if (HERE/'STOP').exists():raise SystemExit('STOP')


def schedule(seeds,offset):
    def draw(seed):
        rng=random.Random(seed+offset)
        return sum([rng.sample([0,1,1,2],4) for _ in range(4)],[])
    return np.array([draw(seed) for seed in seeds])


def estimates(t,age,state,raw,side):
    n=len(state);idx=np.arange(n);rel=state[:,16:32].reshape(n,8,2)
    contrast=(rel[:,:,0]-rel[:,:,1])@np.array([2*a-1 for a,h in prev.SPECS])
    diff=contrast*(1-.7**(age-1))/4
    joint=raw-diff[:,None]*[1,-1,-1,1]
    p=joint@Y;z=joint[:,3];a=p[idx,side];b=p[idx,1-side]
    later=.01+np.minimum(b-z,.25*(1-a))+np.minimum(z,.25*a)
    now=np.column_stack((np.minimum(p,.25).sum(1),np.minimum(np.minimum(.25,b),later)-.5*a,-.5*(a+b)))
    features=np.column_stack((np.ones(n),np.full(n,t/15),age/8,state[:,:16].sum(1),rel.sum((1,2)),abs(contrast),a,b,now,abs(a-b)))
    return joint,features,now


def scores(remaining,f,now,weights):
    result=np.where(remaining>0,now,np.inf)
    if weights is not None:
        code=remaining@[100,10,1]
        for v in np.unique(code):
            rows=code==v
            for action in np.flatnonzero(remaining[rows][0]):
                result[rows,action]+=f[rows]@weights[f'{v}-{action}']
    return result


def rollout(rows,model,quota=None,blind=None,learn=False,greedy=False):
    pairs,truth=inputs(rows);n=len(rows);idx=np.arange(n);bits=np.array([1,2]);age=np.full(n,3)
    source,tab=prev.tables(model['selector']);prior,base=select.old.parameters(FROZEN.parent)
    post=np.tile(prior,(n,1));belief=np.tile(prev.initial(source,model['mass']),(n,1));debt=np.zeros(n,int)
    history=[];features=[];pred=[];raw=[];old=[];remaining=[];immediate=[]
    for t in range(16):
        if t%4==0:left=np.tile([1,2,1],(n,1))
        pair=pairs[:,t];tie=np.array([rw[t][1] for rw in rows]);emission=tab[pair[:,0],pair[:,1]]
        _,_,_,prior_joint,values=select.choose(t,pair,tie,post,debt,base)
        side=np.where(values[idx,1+tie]<=values[idx,2-tie],tie,1-tie)
        p=np.einsum('ij,ijk->ik',belief,emission)
        joint,f,now=estimates(t,age,belief,p,side)
        if quota is None:
            q=scores(left,f,now,None if greedy else model['weights'])
            size=ORDER[np.round(q[:,ORDER],8).argmin(1)]
        else:size=quota[:,t]
        if learn:
            remaining.append(left.copy());features.append(f);immediate.append(now)
        assert (left[idx,size]>0).all()
        left[idx,size]-=1
        if t%4==3:assert not left.any()
        k=np.where(size==1,1+side,np.where(size==2,3,0))
        labels=truth[:,t]
        if blind is not None:labels=labels^((blind[:,t,0,None]&bits)==0)
        seen=np.where(k[:,None]&bits,labels,-1)
        history.append(np.column_stack((k,np.zeros((n,2),int),seen)))
        pred.append(joint);raw.append(p);old.append(prior_joint)
        compatible=((seen[:,:,None]<0)|(seen[:,:,None]==Y.T)).all(1)
        w=belief*(emission*compatible[:,None,:]).sum(2)
        belief=prev.evolve(w/w.sum(1,keepdims=True),source)
        post=select.update(post,pair,k,seen,prior,base);debt+=size-1;age=np.where(size==2,1,age+1)
    log=np.stack(history,1)
    if learn:return log,np.stack(remaining,1),np.stack(features,1),np.stack(immediate,1)
    p=np.stack(pred,1).reshape(-1,4)
    return dict(full=decision(log,p),raw=decision(log,np.stack(raw,1).reshape(-1,4)),
                matchedOld=decision(log,np.stack(old,1).reshape(-1,4))),p


def dataset(out,pilot):
    seeds=range(271000,271000+(96 if pilot else 2048));rows=[scene(s,TRAIN[i%len(TRAIN)]) for i,s in enumerate(seeds)]
    quota=schedule(seeds,27000000);guard(out)
    return rollout(rows,prev.model(PREV/'results'),quota,learn=True)


def regress(out,data,check=None):
    log,left,f,now=data;action=SIZES[log[:,:,0]];weights={};stats={};n=len(log)*4;future=np.zeros(n)
    for step in reversed(range(4)):
        guard(out);rem=left[:,step::4].reshape(n,3);feat=f[:,step::4].reshape(n,-1);act=action[:,step::4].reshape(n)
        code=rem@[100,10,1]
        for v in np.unique(code):
            for a in np.flatnonzero(rem[code==v][0]):
                key=f'{v}-{a}';loc=(code==v)&(act==a);x=feat[loc];y=future[loc];assert len(x)>0
                if check is None:
                    penalty=np.eye(x.shape[1])*2;penalty[0,0]=0
                    coef=np.linalg.solve(x.T@x+penalty,x.T@y)
                else:
                    coef=np.array(check[key]);grad=x.T@(x@coef-y);grad[1:]+=2*coef[1:]
                    assert np.max(np.abs(grad))<1e-7
                weights[key]=coef.tolist();stats[key]=[len(x),float(np.mean((x@coef-y)**2))]
        future=scores(rem,feat,now[:,step::4].reshape(n,3),weights).min(1)
    assert sum(v[0] for v in stats.values())==n*4
    return weights,stats


def fit(out,pilot):
    data=dataset(out,pilot);weights,stats=regress(out,data)
    dump(out/'fit.json.gz',dict(pilot=pilot,features=FEATURES,weights=weights,stats=stats,observed=data[0].tolist()))
    print('fit',len(data[0]),len(weights),flush=True)


def model(out):return dict(prev.model(PREV/'results'),weights=load(out/'fit.json.gz')['weights'])


def experiment(out,arms,seeds):
    config=model(out);network=load(NETWORK)['models'];result={}
    for arm in arms:
        guard(out);rows=[scene(s,arm) for s in seeds];pairs,_=inputs(rows)
        log,p=rollout(rows,config);main=log['full'];alt,q=rollout(rows,config,blind=main)
        assert all(np.array_equal(v,alt[k]) for k,v in log.items()) and np.array_equal(p,q)
        log['pause']=select.counts(rows,main[:,:,0],'pause')
        fixed=rollout(rows,config,np.tile([2,0,1,1]*4,(len(rows),1)))[0]
        log.update(fixed=fixed['full'],plainFixed=fixed['raw'])
        log['shift']=rollout(rows,config,np.roll(SIZES[main[:,:,0]],-1,axis=0))[0]['full']
        log['random']=rollout(rows,config,schedule(seeds,28000000))[0]['full']
        log['greedy']=rollout(rows,config,greedy=True)[0]['full']
        log['single']=prev.filtering(rows,config,'single',np.ones((len(rows),16),int))[0]['full']
        log['renew']=prev.filtering(rows,config,'full')[0]['full']
        current=select.simulate(rows,select.old.parameters(FROZEN.parent),'adaptive');log['current']=current
        log['net']=decision(current,prev.prev.predict(pairs,prev.prev.memory(pairs,current[:,:,3:]),network))
        assert set(log)==set(METHODS)
        result[arm]=dict(log={k:v.tolist() for k,v in log.items()},prob=np.round(p*1e9).astype(int).reshape(-1,16,4).tolist())
        print(arm,len(rows),flush=True)
    return result

def run(out,stage,pilot):
    guard(out);out.mkdir(exist_ok=True,parents=True)
    seeds=[273999] if pilot else list(range(274000,274128))
    if stage=='fit':fit(out,pilot)
    elif stage in GROUPS:dump(out/(stage+'.json.gz'),experiment(out,GROUPS[stage],seeds))
    elif stage=='audit':
        from verify1196 import verify
        verify(out,seeds,pilot)
    else:
        from lives1196 import batch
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
