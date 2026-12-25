"""Frozen policy transfer and equal-budget paired probes. Only receive() sees verified labels."""
import argparse, itertools, math, random, subprocess, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'trust_1190'
sys.path.insert(0,str(PREV))
import run1190 as r
from run1190 import dump, load, encode, digest
from audit import scalar, readout, inspect
import numpy as np

BASE=('stable','partial','independent','return','swap')
NOVEL=('same','opposite','noisySame','noisyOpp','switch','iid')
OLD=tuple('mix'+str(i) for i in range(8))+('never','direct','pause')
PROBE=('delta','last','count','pause','refit')
FIELDS=('checks','checkedTrue','missed','paused','wrong','waits','cents')
STAGES=('choose','fixed','pairs','life0','resume0','life1','resume1','life2','resume2','audit')


def guard(out):
    r.guard(out)
    if (HERE/'STOP').exists(): raise SystemExit('STOP')


def scene(seed,arm):
    if arm in BASE:return r.scene(seed,arm)
    rng=random.Random(seed+11000000)
    rows=[]
    for t in range(16):
        pair,j=rng.sample(range(4),2),rng.randrange(2)
        y,u=rng.randrange(2),rng.random()
        same={'same':True,'opposite':False,'noisySame':u<.85,'noisyOpp':u>=.85,'switch':t<8,'iid':u<.5}[arm]
        truth=[y,y];truth[1-j]^=int(not same)
        rows.append([pair,j,truth])
    return rows


def metrics(checked,unasked,pauses,wait):
    wrong=sum(z for z,p in zip(unasked,pauses,strict=True) if not p)
    return [len(checked),sum(checked),sum(unasked),sum(pauses),wrong,int(wait),100*wrong+25*sum(pauses)+int(wait)]


def baseline(rows,schedule,m):
    trace=r.episode(rows,schedule,m,False)
    audited,_=inspect(rows,schedule,trace,m)
    records=[];actions=[]
    for t,(q,y,_,_) in enumerate(trace):
        j=q['j'];z=rows[t][2][1-j]
        old=[q['asked'],q['prior'],q['conditional'],q['gain']];versions=[old,q['refit']]
        step=[]
        for i in range(8):
            wait=versions[(i>>1)&1][3]>.01
            p=versions[i>>2][2][y] if wait else versions[i&1][1]
            step.append([int(p>.25),int(wait)])
        step.extend([[int(q['refit'][1]>.25),0],[int(q['direct']>0),0],[1,0]])
        rec=[metrics([y],[z],[pause],wait) for pause,wait in step]
        for i,k in ((0,5),(7,4),(9,6),(10,9)):
            assert rec[i]==audited[t,k,[0,1,4,2,5,8,13]].tolist()
        records.append(rec);actions.append([j,y,step])
    return actions,np.sum(records,axis=0).tolist()


def relation(w):
    probs=[(1-w)/2,(1+w)/2]
    gain=.25-sum(min(v,.25) for v in probs)/2
    return [gain>.01,[int(v>.25) for v in probs] if gain>.01 else [1,1]]


def initial():return dict(w=0.,last=0,signed=0,n=0)


def request(t,j,s):
    if t in (0,5,10):return dict(check=[j,1-j],wait=False,pause=[])
    if t in (1,6,11):return dict(check=[],wait=False,pause=[1,1])
    wait,pause=relation(s['w'])
    return dict(check=[j],wait=wait,pause=pause)


def receive(s,answers):
    if len(answers)!=2:return s
    a,b=answers
    sign=(2*a-1)*(2*b-1)
    return dict(w=.25*s['w']+.75*sign,last=sign,signed=s['signed']+sign,n=s['n']+1)


def paired(rows,m,flip=False):
    h=r.old.initial();s=initial();log=[];trace=[];records=[]
    for t,(pair,j,truth) in enumerate(rows):
        q=request(t,j,s);ids=q['check'];other=[i for i in (0,1) if i not in ids]
        labels=truth.copy()
        if flip:
            for i in other:labels[i]^=1
        if len(ids)==1:
            x,z=[r.old.prev.features(h,i,m) for i in (pair[j],pair[1-j])]
            a,p,c,g=r.distribution(x,z,m['refit']['weights'])
            def rebuild(src):
                fast,slow,_=r.old.prev.old.features(h[:15],src,m)
                return readout(log,src,fast,slow,h[12:15])
            ra,rp,rc,rg=scalar(rebuild(pair[j]),rebuild(pair[1-j]),m['refit']['weights'])
            assert max(abs(v-w) for v,w in zip([a,p,*c,g],[ra,rp,*rc,rg],strict=True))<1e-10
            acts=[[q['wait'],q['pause']],relation(s['last']),relation(s['signed']/(s['n']+1)),
                  [False,[1,1]],[g>.01,[int(v>.25) for v in c] if g>.01 else [int(p>.25)]*2]]
        else:acts=[[False,q['pause']] for _ in PROBE]
        answers=[labels[i] for i in ids]
        decisions=[[[v[answers[0]]] if len(ids)==1 else v,int(w)] for w,v in acts]
        for i,y in zip(ids,answers,strict=True):
            h=r.old.update(h,pair[i],y,m);log.append([pair[i],y])
        s=receive(s,answers)
        trace.append([q,answers,decisions,s])
        records.append([metrics(answers,[labels[i] for i in other],*act) for act in decisions])
    assert len(log)==16 and s['n']==3
    return trace,np.sum(records,axis=0).tolist()


def simulate(out,stage,seeds,m):
    data={}
    for seed in seeds:
        guard(out);per={};twins=None
        for arm in (BASE if stage=='choose' else BASE+NOVEL):
            rows=scene(seed,arm)
            if stage=='pairs':
                trace,total=paired(rows,m)
                assert trace==paired(rows,m,True)[0]
            else:
                trace,total=baseline(rows,stage,m)
                if arm in NOVEL:
                    if twins is None:twins=trace
                    assert trace==twins
            assert all(x[0]==16 and x[6]==100*x[4]+25*x[3]+x[5] for x in total)
            per[arm]=dict(trace=trace,total=total)
        data[seed]=per
    dump(out/(stage+'.json.gz'),data)
    print(stage,len(data),flush=True)


def run(out,stage,pilot):
    guard(out);out.mkdir(parents=True,exist_ok=True)
    seeds=[257999] if pilot else list(range(258000,258128))
    fit=load(PREV/'results/fit.json.gz');assert not fit['pilot']
    if stage in ('choose','fixed','pairs'):simulate(out,stage,seeds,fit['models'])
    elif stage=='audit':
        from verify1191 import verify
        verify(out,seeds,pilot)
    else:
        from lives1191 import batch
        batch(out,stage,seeds,pilot)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser();cli.add_argument('out',type=Path);cli.add_argument('--pilot',action='store_true')
    cli.add_argument('--stage',choices=STAGES);args=cli.parse_args()
    if args.stage:run(args.out,args.stage,args.pilot)
    else:
        if args.out.exists():raise FileExistsError(args.out)
        for stage in STAGES:
            if args.pilot and stage[-1] in '12':continue
            subprocess.run([sys.executable,'-B',__file__,str(args.out),'--stage',stage]+(['--pilot'] if args.pilot else []),check=True)
