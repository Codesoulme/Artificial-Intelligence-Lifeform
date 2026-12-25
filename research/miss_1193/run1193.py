"""Split timing from targeting with a fixed prior and a fixed verification budget."""
import argparse, random, subprocess, sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'allocation_1192'
sys.path.append(str(PREV))
import run1192 as old
from run1192 import load,dump,digest,encode,BASE,NOVEL,NEW,Y,SIZES,INDICES,entropy,update,counts,refit,r

EXTRA=('lowContrast','drop','rise','drift')
GROUPS=dict(base=BASE,relations=NOVEL,new=NEW,extra=EXTRA)
ARMS=BASE+NOVEL+NEW+EXTRA
LIVES=('partial','drop','drift','twice')
POLICIES=('adaptive','old','target','timing','shift','single','fixed','noInfo','refit','count','matchedCount','matchedPause')
STAGES=list(GROUPS)+[s+str(i) for i in range(4) for s in ('life','resume')]+['audit']
FROZEN=PREV/'results/fit.json.gz'


def guard(out):
    old.guard(out)
    if (HERE/'STOP').exists():raise SystemExit('STOP')


def scene(seed,arm):
    if arm not in EXTRA:return old.scene(seed,arm)
    order=random.Random(seed+16000000).sample(range(4),4)
    public=random.Random(seed+17000000);noise=random.Random(seed+18000000)
    rows=[]
    for t in range(16):
        pair=public.sample(range(4),2);tie=public.randrange(2)
        def probability(src):
            rank=order.index(src);high=rank<2
            if arm=='lowContrast':return .7 if high else .2
            if arm=='drop' and t>=6 and rank==0:return .05
            if arm=='rise' and t>=9 and rank==2:return .9
            frac=max(0,min(1,(t-3)/8)) if arm=='drift' else 0
            return .05+.85*((1-frac) if high else frac)
        rows.append([pair,tie,[int(noise.random()<probability(s)) for s in pair]])
    return rows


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
    bonus=.5*np.column_stack((np.zeros(n),marginal-.5,marginal.sum(1)-1))
    original=np.where(allowed,np.round(score,10),np.inf)
    revised=np.where(allowed,np.round(score-bonus,10),np.inf)
    order=np.column_stack([1+tie,2-tie,np.full(n,3),np.zeros(n,dtype=int)])
    def select(scores):return order[idx,scores[idx[:,None],order].argmin(1)]
    size=SIZES[select(original if method in ('old','target') else revised)]
    score=original if method in ('old','timing') else revised
    k=select(np.where(SIZES==size[:,None],score,np.inf))
    wait=waits[idx,k];pause=(marginal>.25+1e-12).astype(int)
    masks=np.repeat((pause[:,0]+2*pause[:,1])[:,None],2,axis=1)
    for j in (0,1):
        loc=k==j+1;z=joint[:,3];p=marginal[:,j];q=marginal[:,1-j]
        for y,v in enumerate(((q-z)/(1-p),z/p)):
            masks[loc,y]=(1<<(1-j))*np.where(wait,v>.25+1e-12,pause[:,1-j])[loc]
    masks[k==3]=0
    return k,wait.astype(int),masks,joint,score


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


def experiment(out,arms,seeds):
    params=old.parameters(PREV/'results');m=load(r.HERE/'results/fit.json.gz')['models'];result={}
    for arm in arms:
        guard(out);rows=[scene(seed,arm) for seed in seeds];n=len(rows)
        data={};fixed=np.tile([2,0,1,1,1]*3+[1],(n,1));single=np.ones_like(fixed)
        for name in POLICIES[:8]:
            quota={'fixed':fixed,'single':single}.get(name)
            if name=='shift':quota=np.roll(SIZES[data['adaptive'][:,:,0]],-1,axis=0)
            data[name]=simulate(rows,params,name,quota)
        for name in POLICIES[:4]:
            assert np.array_equal(data[name],simulate(rows,params,name,blind=data[name]))
        assert np.array_equal(data['old'],old.simulate(rows,params,'adaptive'))
        data['refit']=refit(rows,m)
        ties=np.array([[v[1]+1 for v in rw] for rw in rows]);paired=np.where(fixed==1,ties,np.where(fixed==2,3,0))
        for name in POLICIES[9:]:
            ids=data['adaptive'][:,:,0] if name.startswith('matched') else paired
            data[name]=counts(rows,ids,name)
        result[arm]={k:v.tolist() for k,v in data.items()}
        print(arm,n,flush=True)
    return result


def run(out,stage,pilot):
    guard(out);out.mkdir(exist_ok=True,parents=True)
    seeds=[261999] if pilot else list(range(262000,262128))
    if stage in GROUPS:
        dump(out/(stage+'.json.gz'),experiment(out,GROUPS[stage],seeds))
    elif stage=='audit':
        from verify1193 import verify
        verify(out,seeds,pilot)
    else:
        from lives1193 import batch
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
