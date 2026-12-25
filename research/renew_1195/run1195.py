"""Estimate persistence from paired observations and allocate verification to refresh evidence."""
import argparse,random,subprocess,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'history_1194'
sys.path.append(str(PREV))
import run1194 as prev
from run1194 import load,dump,encode,digest,BASE,NOVEL,NEW,EXTRA,CROSS,INDICES,SIZES,Y,FROZEN,inputs,decision
select=prev.old
NETWORK=PREV/'results/fit.json.gz'
SPECS=[(acc,h) for acc in (.98,.85) for h in (0.,.05,.15,.35)]
RENEW=('constant','change','brief','noiseConstant','noiseChange','noiseBrief')
CHANGED=RENEW[1:3]+RENEW[4:];UNCHANGED=RENEW[::3]
GROUPS=dict(prev.GROUPS,renew=RENEW);ARMS=prev.ARMS+RENEW
LIVES=('change','switch','noiseBrief','drop')
STAGES=['fit',*GROUPS]+[s+str(i) for i in range(4) for s in ('life','resume')]+['audit']
METHODS=('full','still','uniform','matchedOld','pause','passive','neither','fixed','single','shift','current','net')


def guard(out):
    prev.guard(out)
    if (HERE/'STOP').exists():raise SystemExit('STOP')


def boundary(seed):return random.Random(seed+23000000).randrange(4,12)


def relation(seed,flips,noise):
    public=random.Random(seed+22000000);bits=random.Random(seed+24000000)
    same=bits.randrange(2);rows=[]
    for t in range(16):
        pair=public.sample(range(4),2);j=public.randrange(2)
        same^=int(t in flips);y=bits.randrange(2);other=y^int(not same)^int(bits.random()<noise)
        rows.append([pair,j,[y,other]])
    return rows


def scene(seed,arm):
    if arm not in RENEW:return prev.scene(seed,arm)
    t=boundary(seed);i=RENEW.index(arm)
    return relation(seed,([],[t],[t,t+2])[i%3],.1 if i>=3 else 0.)


def sample(i):
    seed=267000+i;k=i%12;clock=random.Random(seed+25000000)
    if k<8:
        arm=('stable','partial','independent','swap','same','opposite','noisySame' if i//12%2==0 else 'noisyOpp','iid')[k]
        rows=scene(seed,arm)
    elif k<10:
        rows=relation(seed,[t for t in range(1,16) if clock.random()<(.05 if k==8 else .15)],.02)
    else:rows=relation(seed,clock.sample(range(3,14),k-9),0.)
    keep=sorted(random.Random(seed+26000000).sample(range(16),8))
    return [[t,*rows[t][0],*rows[t][2]] for t in keep]


def tables(selector):
    source=np.array(selector['prior'][:16]);source/=source.sum()
    emission=select.old.emissions(selector['param'])[:,:,:16,:]
    pairs=np.array([[p/2,(1-p)/2,(1-p)/2,p/2] for acc,_ in SPECS for p in (acc,1-acc)]+[[.25]*4])
    table=np.concatenate((emission,np.broadcast_to(pairs,(4,4,17,4))),2)
    return source,table


def evolve(w,source,still=False):
    result=w.copy();s=w[:,:16]
    result[:,:16]=.92*s+.06*s[:,::-1]+.02*s.sum(1,keepdims=True)*source
    if not still:
        rates=np.array([h for _,h in SPECS])[None,:,None];rel=w[:,16:32].reshape(-1,8,2)
        result[:,16:32]=((1-rates)*rel+rates*rel[:,:,::-1]).reshape(-1,16)
    return result


def initial(source,mass):
    return np.r_[source*mass[0],np.repeat(np.array(mass[1:9])*.5,2),mass[-1]]


def fit(out,pilot):
    selector=load(FROZEN)['history'][-1];source,table=tables(selector)
    n=48 if pilot else 2048;observed=[sample(i) for i in range(n)]
    likelihood=np.ones((n,16,33));t,i,j,y,z=np.array(observed).transpose(2,0,1)
    likelihood[np.arange(n)[:,None],t]=table[i,j,:,2*y+z]
    state=np.tile(initial(source,[1.]*10),(n,1))
    for t in range(16):state=evolve(state*likelihood[:,t],source)
    ll=np.column_stack((state[:,:16].sum(1),state[:,16:32].reshape(n,8,2).sum(2),state[:,32]))
    mass=np.full(10,.1);curve=[]
    for step in range(25):
        guard(out);p=ll*mass;total=p.sum(1,keepdims=True)
        curve.append(dict(mass=mass.tolist(),loss=float(-np.log(total).mean())))
        mass=(1+(p/total).sum(0))/(n+10)
    dump(out/'fit.json.gz',dict(pilot=pilot,observed=observed,likelihood=ll.tolist(),curve=curve))
    print('fit',n,curve[0]['loss'],curve[-1],flush=True)


def model(out):return dict(selector=load(FROZEN)['history'][-1],mass=load(out/'fit.json.gz')['curve'][-1]['mass'])


def bonus(post,age,t):
    rel=post[:,16:32].reshape(-1,8,2);strength=np.array([2*a-1 for a,_ in SPECS])
    uncertainty=rel.sum((1,2))-abs((rel[:,:,0]-rel[:,:,1])@strength)
    return .24*uncertainty*np.minimum(1,age/3)*min(1,(15-t)/3)


def filtering(rows,model,mode,quota=None,blind=None):
    pairs,truth=inputs(rows);n=len(rows);idx=np.arange(n);bits=np.array([1,2]);age=np.full(n,3)
    source,tab=tables(model['selector']);prior,base=select.old.parameters(FROZEN.parent)
    post=np.tile(prior,(n,1));debt=np.zeros(n,dtype=int)
    versions=['full','still','uniform'] if mode=='full' else ['full','still'] if mode=='passive' else ['full']
    states={name:np.tile(initial(source,[.1]*10 if name=='uniform' else model['mass']),(n,1)) for name in versions}
    preds={name:[] for name in versions};steps=[];bonuses=[]
    for t in range(16):
        pair=pairs[:,t];tie=np.array([rw[t][1] for rw in rows]);labels=truth[:,t]
        if blind is not None:labels=labels^(blind[:,t,0,None]&bits==0)
        k,wait,masks,joint,scores=select.choose(t,pair,tie,post,debt,base,quota=None if quota is None else quota[:,t])
        if mode=='full':
            b=bonus(states['full'],age,t);bonuses.append(b)
            scores[:,3]=np.round(scores[:,3]-b,10)
            order=np.column_stack([1+tie,2-tie,np.full(n,3),np.zeros(n,dtype=int)])
            k=order[idx,scores[idx[:,None],order].argmin(1)]
        assert (abs(debt+SIZES[k]-1)<=min(2,15-t)).all()
        seen=np.where(k[:,None]&bits,labels,-1)
        steps.append(np.column_stack((k,np.zeros((n,2),int),seen,joint)))
        emission=tab[pair[:,0],pair[:,1]]
        compatible=((seen[:,:,None]<0)|(seen[:,:,None]==Y.T)).all(1)
        likelihood=(emission*compatible[:,None,:]).sum(2)
        for name,w in states.items():
            preds[name].append(np.einsum('ij,ijk->ik',w,emission))
            w=w*likelihood;states[name]=evolve(w/w.sum(1,keepdims=True),source,name=='still')
        post=select.update(post,pair,k,seen,prior,base);debt+=SIZES[k]-1;age=np.where(k==3,1,age+1)
    assert not debt.any()
    trace=np.stack(steps,1);log=trace[:,:,:5].astype(int)
    preds['matchedOld']=[trace[:,:,5:]]
    pred={m:np.stack(ps,1).reshape(-1,4) for m,ps in preds.items()}
    return {m:decision(log,p) for m,p in pred.items()},pred['full'],np.array(bonuses).T


def experiment(out,arms,seeds):
    config=model(out);network=load(NETWORK)['models'];result={}
    for arm in arms:
        guard(out);rows=[scene(seed,arm) for seed in seeds];pairs,_=inputs(rows)
        log,p,b=filtering(rows,config,'full');main=log['full']
        alt,q,c=filtering(rows,config,'full',blind=main)
        assert all(np.array_equal(log[k],alt[k]) for k in log) and np.array_equal(p,q) and np.array_equal(b,c)
        passive=filtering(rows,config,'passive')[0];current=passive['matchedOld']
        assert np.array_equal(current,select.simulate(rows,select.old.parameters(FROZEN.parent),'adaptive'))
        log.update(passive=passive['full'],neither=passive['still'],current=current,
                   net=decision(current,prev.predict(pairs,prev.memory(pairs,current[:,:,3:]),network)),
                   pause=select.counts(rows,main[:,:,0],'pause'))
        for m,schedule in [('fixed',np.tile([2,0,1,1]*4,(len(rows),1))),('single',np.ones((len(rows),16),int)),
                           ('shift',np.roll(SIZES[main[:,:,0]],-1,axis=0))]:
            log[m]=filtering(rows,config,m,schedule)[0]['full']
        assert set(log)==set(METHODS)
        result[arm]=dict(log={k:v.tolist() for k,v in log.items()},prob=np.round(p*1e9).astype(int).reshape(-1,16,4).tolist(),
                         bonus=np.round(b*1e9).astype(int).tolist())
        print(arm,len(rows),flush=True)
    return result


def run(out,stage,pilot):
    guard(out);out.mkdir(exist_ok=True,parents=True)
    seeds=[269999] if pilot else list(range(270000,270128))
    if stage=='fit':fit(out,pilot)
    elif stage in GROUPS:dump(out/(stage+'.json.gz'),experiment(out,GROUPS[stage],seeds))
    elif stage=='audit':
        from verify1195 import verify
        verify(out,seeds,pilot)
    else:
        from lives1195 import batch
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
