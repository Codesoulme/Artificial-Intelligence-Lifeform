"""Estimate the value of waiting relative to the T1188 action from observed pairs only."""
import argparse, math, random, subprocess, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PREV=HERE.parent/'paired_1189'
sys.path.append(str(PREV))
import run1189 as old
from run1189 import encode, digest, dump, load, dot, SCHEDULES, STAGES
import numpy as np

STAGES=STAGES[:-1]+('fixed','audit')
ARMS=old.ARMS+('single','double','delay')
METHODS=('trust','omit','zero','constant','refit','joint','direct','dual','eligible','pause')
DEPLOY=('full','dual','direct','joint','trust')
SIZES={'trust':40,'omit':16,'constant':1}


def guard(out):
    old.guard(out)
    if (HERE/'STOP').exists():raise SystemExit('STOP')


def scene(seed,arm):
    if arm=='delay':return old.scene(seed,'return')
    if arm not in ('train','single','double'):return old.scene(seed,arm)
    if arm=='train' and seed%5==4:return old.scene(seed,'independent')
    rng=random.Random(seed)
    order=rng.sample(range(4),4)
    rng.randint(5,11)
    clock=random.Random(seed+4000000)
    start=clock.randint(4,9)
    length=clock.choice([2,4])
    rows=[]
    for t in range(16):
        high=order[:2]
        if arm=='single':high=[order[int(t>=8)]]
        elif arm=='double':high=order[2:] if 5<=t<11 else order[:2]
        elif t>=start:
            if seed%5==1 or (seed%5==2 and t<start+length):high=order[2:]
            if seed%5==3:high=[order[0],order[2]]
        pair=rng.sample(range(4),2)
        tie=rng.randrange(2)
        rows.append([pair,tie,[int(rng.random()<(.9 if s in high else .05)) for s in pair]])
    return rows


def initial():
    return old.initial()+[0.]*6


def update(h,s,y,models):
    f,b,_=old.prev.old.features(h[:15],s,models)
    recent=next((abs(y-v) for i,v in reversed(h[15]) if i==s),.5)
    values=[(f-y)**2,(b-y)**2,recent]
    return old.update(h[:16],s,y,models)+[(1-rate)*h[16+3*k+i]+rate*val
        for k,rate in enumerate((.6,.15)) for i,val in enumerate(values)]


def distribution(x,z,w):
    a,b,c=dot(w[:34],x),dot(w[:34],z),dot(w[34:],old.pair_features(x,z))
    masses=[math.exp(i*a+j*b+i*j*c) for i in (-1,1) for j in (-1,1)]
    total=sum(masses)
    asked=sum(masses[2:])/total
    prior=(masses[1]+masses[3])/total
    cond=[masses[i+1]/(masses[i]+masses[i+1]) for i in (0,2)]
    gain=min(.25,prior)-(1-asked)*min(.25,cond[0])-asked*min(.25,cond[1])
    return asked,prior,cond,gain


def features(h,x,z,dist,direct):
    asked,prior,(low,high),gain=dist
    direction=high-low
    pflip=(asked if (high>.25)!=(direct>0) else 1-asked)
    base=[1.,x[1],x[2],z[1],z[2],x[6],z[6],asked,prior,direction,abs(direction),
          10*gain,math.tanh(direct),pflip,abs(z[1]-z[2]),abs(x[1]-x[2])]
    return base+[d*scale for scale in (1.,direction,pflip,math.tanh(direct)) for d in h[16:]]


def eligible(cond):
    return (cond[0]>.25)!=(cond[1]>.25)


def training(log,models):
    pairs=[]
    records=[]
    for rows in log:
        h=initial()
        for t,(s,y) in enumerate(rows[:-1]):
            other,v=rows[t+1]
            if other!=s:
                x,z=[old.prev.features(h[:16],i,models) for i in (s,other)]
                pairs.append((x,z,old.pair_features(x,z),2*y+v))
                dist=distribution(x,z,models['joint']['weights'])
                if eligible(dist[2]):
                    direct=dot(models['direct']['weights'],z)
                    delta=(.25 if direct>0 else v)-(.25 if dist[2][y]>.25 else v)
                    records.append([delta,*features(h,x,z,dist,direct)])
            h=update(h,s,y,models)
    return pairs,np.array(records)


def fit(out,pilot):
    prior=load(PREV/'results/fit.json.gz')['models']
    models={m:dict(weights=prior[m]['weights']) for m in DEPLOY[:-1]}
    log=[]
    for i in range(256000,256000+(50 if pilot else 800)):
        rows=scene(i,'train')
        obs=old.prev.old.sample(rows)
        assert obs==old.prev.old.sample(rows,True)
        log.append(obs)
    pairs,records=training(log,models)
    for method,n in SIZES.items():
        guard(out)
        x=records[:,1:n+1]
        y=records[:,0]
        w=np.linalg.solve(x.T@x/len(y)+.002*np.eye(n),x.T@y/len(y))
        residual=x@w-y
        grad=x.T@residual/len(y)+.002*w
        assert len(w)==x.shape[1] and max(abs(grad))<1e-9
        models[method]=dict(weights=w.tolist(),mse=float(np.mean(residual**2)),grad=float(max(abs(grad))))
    data=old.design(pairs,'joint')
    theta=np.zeros(54)
    losses=[]
    for t in range(11):
        guard(out)
        loss,g,H=old.objective(theta,data,True)
        losses.append(loss)
        if t<10:theta-=np.linalg.solve(H,g)
    assert loss<losses[0] and max(abs(g))<1e-7
    models['refit']=dict(weights=theta.tolist(),loss=losses)
    dump(out/'fit.json.gz',dict(pilot=pilot,models=models,observations=log,pairs=len(pairs),
        eligible=len(records),outcomes={str(v):int(sum(records[:,0]==v)) for v in (-.75,-.25,0.,.25,.75)}))
    print('training',len(pairs),len(records),loss,flush=True)


def plan(h,pair,tie,models,schedule='choose',price=1,controls=False):
    p=old.prev.old.predict('dual',h[:15],pair,models)
    j=old.prev.choose(p,tie) if schedule=='choose' else tie
    x,z=[old.prev.features(h[:16],s,models) for s in (pair[j],pair[1-j])]
    dist=distribution(x,z,models['joint']['weights'])
    direct=dot(models['direct']['weights'],z)
    xf=features(h,x,z,dist,direct)
    score=dot(models['trust']['weights'],xf)
    ok=eligible(dist[2])
    q=dict(pair=pair,j=j,p=p,asked=dist[0],prior=dist[1],conditional=dist[2],gain=dist[3],
           direct=direct,eligible=ok,score=score,wait=ok and score>price/100,price=price)
    if controls:
        q['alt']=[dot(models['omit']['weights'],xf[:16]),dot(models['trust']['weights'][:16],xf[:16]),
                  models['constant']['weights'][0]]
        q['refit']=list(distribution(x,z,models['refit']['weights']))
    return q


def decide(q,y):
    return q['conditional'][y]>.25 if q['wait'] else q['direct']>0


def actions(q,y):
    price=q['price']/100
    waits=[q['wait'],*[q['eligible'] and a>price for a in q['alt']],q['refit'][3]>price,
           q['gain']>price,False,False,q['eligible'],False]
    now=q['direct']>0
    after=q['conditional'][y]>.25
    pauses=[after if w else now for w in waits[:4]]
    pauses.extend([(q['refit'][2][y] if waits[4] else q['refit'][1])>.25,
                   after if waits[5] else q['prior']>.25,now,q['p'][1-q['j']]>.25,
                   after if waits[8] else now,True])
    return list(map(int,pauses)),list(map(int,waits))


def episode(rows,schedule,models,delayed):
    h=initial()
    trace=[]
    queue=[]
    for pair,tie,truth in rows:
        q=plan(h,pair,tie,models,schedule,3 if delayed else 1,True)
        trace.append([q])
        queue.append((len(trace)-1,truth[q['j']]))
        if len(queue)>int(delayed):
            t,y=queue.pop(0)
            req=trace[t][0]
            trace[t].extend([y,*actions(req,y)])
            h=update(h,req['pair'][req['j']],y,models)
    for t,y in queue:
        trace[t].extend([y,*actions(trace[t][0],y)])
    return trace


def test(out,pilot):
    fitlog=load(out/'fit.json.gz')
    assert fitlog['pilot']==pilot
    log={}
    for seed in ([256999] if pilot else range(257000,257128)):
        guard(out)
        log[seed]={}
        for arm in ARMS:
            rows=scene(seed,arm)
            log[seed][arm]=dict(rows=rows,traces={s:episode(rows,s,fitlog['models'],arm=='delay') for s in SCHEDULES})
    dump(out/'events.json.gz',log)
    print('tested',len(log),len(ARMS),len(METHODS),flush=True)

def run(out,pilot,stage):
    guard(out)
    out.mkdir(parents=True,exist_ok=True)
    if stage=='fit':fit(out,pilot)
    elif stage=='test':test(out,pilot)
    elif stage in ('life','resume'):
        import individual
        individual.run_stage(out,256999 if pilot else 257000,stage)
    elif stage in ('fixed','audit'):
        import audit
        audit.run(out,pilot,stage=='fixed')
    else:raise ValueError(stage)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser()
    cli.add_argument('out',type=Path)
    cli.add_argument('--stage',choices=STAGES)
    cli.add_argument('--pilot',action='store_true')
    args=cli.parse_args()
    if args.stage:
        run(args.out,args.pilot,args.stage)
    else:
        if args.out.exists():raise FileExistsError(args.out)
        for stage in STAGES:
            subprocess.run([sys.executable,'-B',__file__,str(args.out),'--stage',stage]+
                           (['--pilot'] if args.pilot else []),check=True)
