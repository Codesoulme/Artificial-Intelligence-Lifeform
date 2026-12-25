"""Learn a latent family from observed pairs. No unverified labels are passed to the planner."""
import argparse, math, random, subprocess, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'probe_1191'))
import run1191 as prev
from run1191 import dump,load,digest,encode,r,BASE,NOVEL
import numpy as np

NEW=('early','late','twice','group','onset')
ARMS=BASE+NOVEL+NEW
LIVES=('partial','twice','group','onset')
POLICIES=('adaptive','noInfo','single','fixed','shift','refit','delta','count','pause','matchedCount','matchedPause')
STAGES=['fit','base','relations','new']+[s+str(i) for i in range(4) for s in ('life','resume')]+['audit']
FLIP=list(range(15,-1,-1))+[17,16,18]
BITS=np.array([[(i>>j)&1 for j in range(4)] for i in range(16)])
Y=np.array([[0,0],[0,1],[1,0],[1,1]])
SIZES=np.array([0,1,1,2]);INDICES=([],[0],[1],[0,1])


def guard(out):
    prev.guard(out)
    if (HERE/'STOP').exists():raise SystemExit('STOP')


def scene(seed,arm):
    if arm not in NEW:return prev.scene(seed,arm)
    order=random.Random(seed+14000000).sample(range(4),2)
    noise=random.Random(seed+15000000)
    rows=prev.scene(seed,'same')
    for t,(pair,j,truth) in enumerate(rows):
        same={'early':t<4,'late':t>=12,'twice':not 4<=t<11,
              'group':(pair[0] in order)==(pair[1] in order),'onset':noise.random() < (.5 if t<8 else .9)}[arm]
        truth[1-j]^=int(not same)
    return rows


def evidence(seed):
    i=seed-259000
    arm=('stable','partial','independent','swap','same','opposite','noisySame' if (i//8)%2==0 else 'noisyOpp','iid')[i%8]
    picks=sorted(random.Random(seed+13000000).sample(range(16),8))
    rows=scene(seed,arm)
    return [[t,*rows[t][0],*rows[t][2]] for t in picks]


def emissions(p):
    low,high,strength=p
    prob=low+(high-low)*BITS
    table=np.zeros((4,4,19,4))
    for i in range(4):
        for j in range(4):
            for k,(a,b) in enumerate(Y):
                table[i,j,:16,k]=(prob[:,i] if a else 1-prob[:,i])*(prob[:,j] if b else 1-prob[:,j])
                v=strength if a==b else 1-strength
                table[i,j,16:,k]=[v/2,(1-v)/2,.25]
    assert np.allclose(table.sum(3),1)
    return table


def fit(out,pilot):
    n=32 if pilot else 1024
    obs=[evidence(i) for i in range(259000,259000+n)]
    records=np.array(obs);_,i,j,a,b=records.transpose(2,0,1)
    p=[.15,.8,.88];prior=np.array([.5/16]*16+[.2,.2,.1]);history=[]
    high0=BITS.T[i];high1=BITS.T[j];equal=(a==b)
    for _ in range(21):
        guard(out)
        ll=emissions(p)[i,j,:,2*a+b].prod(axis=1)*prior
        post=ll/ll.sum(1,keepdims=True)
        history.append(dict(param=p,prior=prior.tolist(),loss=float(-np.log(ll.sum(1)).mean())))
        weights=post[:,None,:16];counts=[]
        for u,v in ((1-high0,1-high1),(high0,high1)):
            counts.append(float((1+(weights*(a[:,:,None]*u+b[:,:,None]*v)).sum())/(2+(weights*(u+v)).sum())))
        matches=post[:,16]*equal.sum(1)+post[:,17]*(~equal).sum(1)
        p=counts+[float((1+matches.sum())/(2+8*post[:,16:18].sum()))]
        prior=(1+post.sum(0))/(19+n)
    dump(out/'fit.json.gz',dict(pilot=pilot,observations=obs,history=history))
    print('fit',n,history[0]['loss'],history[-1]['loss'],history[-1]['param'],flush=True)


def parameters(out):
    h=load(out/'fit.json.gz')['history'][-1]
    return np.array(h['prior']),emissions(h['param'])


def entropy(a):return -(a*np.log(a)).sum(-1)


def choose(t,pair,tie,post,debt,table,method='adaptive',quota=None):
    n=len(tie);idx=np.arange(n);L=table[pair[:,0],pair[:,1]]
    joint=np.einsum('ni,nik->nk',post,L,optimize=False)
    marginal=joint@Y
    risks=np.minimum(marginal,.25)
    costs=np.zeros((n,4));costs[:,0]=risks.sum(1)
    info=np.zeros_like(costs);waits=np.zeros_like(costs,dtype=bool)
    info[:,3]=entropy(joint)-(post*entropy(L)).sum(1)
    for j in (0,1):
        prob=L@Y[:,j]
        p=marginal[:,j];q=marginal[:,1-j];z=joint[:,3]
        future=np.minimum(q-z,.25*(1-p))+np.minimum(z,.25*p)+.01
        costs[:,j+1]=np.minimum(risks[:,1-j],future)
        waits[:,j+1]=future<risks[:,1-j]-1e-12
        info[:,j+1]=-p*np.log(p)-(1-p)*np.log1p(-p)+(post*(prob*np.log(prob)+(1-prob)*np.log1p(-prob))).sum(1)
    score=costs+(.25+.035*debt[:,None])*SIZES+.015*abs(SIZES-1)
    if method!='noInfo':score-=.12*(15-t)/16*info
    gap=debt[:,None]+SIZES-1
    allowed=abs(gap)<=min(2,15-t)
    if quota is not None:allowed &= SIZES==quota[:,None]
    assert allowed.any(1).all()
    score=np.where(allowed,np.round(score,10),np.inf)
    order=np.column_stack([1+tie,2-tie,np.full(n,3),np.zeros(n,dtype=int)])
    k=order[idx,score[idx[:,None],order].argmin(1)]
    wait=waits[idx,k];pause=(marginal>.25+1e-12).astype(int)
    masks=np.repeat((pause[:,0]+2*pause[:,1])[:,None],2,axis=1)
    for j in (0,1):
        loc=k==j+1;z=joint[:,3];p=marginal[:,j];q=marginal[:,1-j]
        for y,v in enumerate(((q-z)/(1-p),z/p)):
            masks[loc,y]=(1<<(1-j))*np.where(wait,v>.25+1e-12,pause[:,1-j])[loc]
    masks[k==3]=0
    return k,wait.astype(int),masks,joint,score


def update(post,pairs,k,observed,prior,table):
    L=table[pairs[:,0],pairs[:,1]]
    mask=((k[:,None]&1==0)|(Y[:,0]==observed[:,0,None]))&((k[:,None]&2==0)|(Y[:,1]==observed[:,1,None]))
    likelihood=(L*mask[:,None,:]).sum(-1)
    w=post*likelihood;w/=w.sum(1,keepdims=True)
    return .92*w+.06*w[:,FLIP]+.02*prior


def simulate(rows,params,method,quota=None,blind=None):
    prior,table=params;n=len(rows);post=np.tile(prior,(n,1));debt=np.zeros(n,dtype=int);history=[]
    for t in range(16):
        pairs=np.array([rw[t][0] for rw in rows]);tie=np.array([rw[t][1] for rw in rows]);truth=np.array([rw[t][2] for rw in rows])
        if blind is not None:truth^=(blind[:,t,0,None]&np.array([1,2])==0).astype(int)
        k,wait,masks,_,_=choose(t,pairs,tie,post,debt,table,method,None if quota is None else quota[:,t])
        seen=np.where(k[:,None]&np.array([1,2]),truth,-1)
        pause=masks[np.arange(n),np.maximum(0,seen.max(1))]
        history.append(np.column_stack([k,wait,pause,seen]))
        post=update(post,pairs,k,seen,prior,table);debt+=SIZES[k]-1
    assert not debt.any()
    return np.stack(history,1)


def counts(rows,selected,method):
    result=[]
    for rw,trajectory in zip(rows,selected,strict=True):
        s=prev.initial();steps=[]
        for (_,j,truth),k in zip(rw,trajectory,strict=True):
            ids=INDICES[k];answers=[truth[i] for i in ids];wait=False;pause=3-k
            if len(ids)==1 and method not in ('pause','matchedPause'):
                w=s['w'] if method=='delta' else s['signed']/(1+s['n'])
                wait,acts=prev.relation(w);pause*=acts[answers[0]]
            s=prev.receive(s,answers)
            steps.append([k,int(wait),pause,*[truth[i] if i in ids else -1 for i in range(2)]])
        result.append(steps)
    return np.array(result,dtype=int)


def refit(rows,m):
    out=[]
    for rw in rows:
        log=[];h=r.initial()
        for pair,tie,truth in rw:
            q=r.plan(h,pair,tie,m,controls=True);j=q['j'];y=truth[j];_,p,c,g=q['refit'];wait=g>.01
            pause=(2-j)*int((c[y] if wait else p)>.25)
            log.append([1+j,int(wait),pause,y if j==0 else -1,y if j==1 else -1]);h=r.update(h,pair[j],y,m)
        out.append(log)
    return np.array(out)


def experiment(out,arms,seeds):
    params=parameters(out);m=load(r.HERE/'results/fit.json.gz')['models'];result={}
    for arm in arms:
        guard(out);rows=[scene(seed,arm) for seed in seeds];n=len(rows)
        data={};fixed=np.tile([2,0,1,1,1]*3+[1],(n,1));single=np.ones_like(fixed)
        for name in POLICIES[:5]:
            quota={'fixed':fixed,'single':single}.get(name)
            if name=='shift':quota=np.roll(SIZES[data['adaptive'][:,:,0]],-1,axis=0)
            data[name]=simulate(rows,params,name,quota)
        assert np.array_equal(data['adaptive'],simulate(rows,params,'adaptive',blind=data['adaptive']))
        data['refit']=refit(rows,m)
        ties=np.array([[v[1]+1 for v in rw] for rw in rows]);paired=np.where(fixed==1,ties,np.where(fixed==2,3,0))
        for name in POLICIES[6:]:
            ids=data['adaptive'][:,:,0] if name.startswith('matched') else ties if name=='pause' else paired
            data[name]=counts(rows,ids,name)
        result[arm]={k:v.tolist() for k,v in data.items()}
        print(arm,n,flush=True)
    return result


def run(out,stage,pilot):
    guard(out);out.mkdir(exist_ok=True,parents=True)
    seeds=[260999] if pilot else list(range(261000,261128))
    if stage=='fit':fit(out,pilot)
    elif stage in ('base','relations','new'):
        dump(out/(stage+'.json.gz'),experiment(out,dict(base=BASE,relations=NOVEL,new=NEW)[stage],seeds))
    elif stage=='audit':
        from verify1192 import verify
        verify(out,seeds,pilot)
    else:
        from lives1192 import batch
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
