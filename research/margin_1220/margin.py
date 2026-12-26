"""Compare each visible receipt class with the strongest competing class."""
from types import FunctionType,SimpleNamespace
from pathlib import Path
import sys,os,argparse,hashlib,json,gzip
import numpy as np
HERE=Path(__file__).resolve().parent
CTX=HERE.parent/'context_1217'
sys.path.insert(0,str(CTX))
import context_key as ctx
from context_key import net,project,prior,learn,objective,fingerprint,lesson,blind,schedule,SEEDS,OPTIONS
ARMS=('original','margin')


def stop():
    ctx.stop()
    for d in (HERE,HERE/'results',HERE/'evidence',CTX,CTX/'results',HERE.parent/'replay_1218',HERE.parent/'pressure_1219'):
        if (d/'STOP').exists():raise SystemExit('STOP')


def common():
    parser=argparse.ArgumentParser()
    for k in ('dest','base','gate'):parser.add_argument(k,type=Path)
    parser.add_argument('seed',type=int,choices=SEEDS)
    parser.add_argument('trained',type=Path)
    return parser


def init(base,gate,seed,trained):
    stop();p,w,initial,identity=ctx.restore(base,gate,seed,'cue',trained)
    for value in p.values():value.flags.writeable=False
    return p,w,{k:v.copy() for k,v in initial.items()},identity


def duel(z,y,positive):
    assert z.shape==(4,) and 0<=y<4
    j=max((i for i in range(4) if i!=y),key=z.v.__getitem__)
    gap=z.v[j]-z.v[y] if positive else z.v[y]-z.v[j]
    zero=np.zeros((),z.v.dtype)
    loss=np.logaddexp(zero,gap)
    scale=np.exp(-np.logaddexp(zero,-gap))
    g=np.zeros_like(z.v)
    g[j]=scale if positive else -scale;g[y]=-g[j]
    return net.Tensor(loss,(z,),lambda u:z.addgrad(g*u.reshape(())))


def task(z,labels,graph):
    assert z.shape==(3,1,4) and labels.shape==(3,1)
    y=labels[0,0];assert labels[1,0]==y
    yes=duel(z[0,0],y,True);no=duel(z[1,0],y,False)
    old=graph.cross(z[2:],labels[2:])
    return (yes+no+old)*(1/3)


def local(fn,**overrides):
    copy=FunctionType(fn.__code__,dict(fn.__globals__,**overrides),fn.__name__,fn.__defaults__,fn.__closure__)
    copy.__kwdefaults__=fn.__kwdefaults__
    return copy


def run(p,w,proj,batch,arm,*,grad=True,mode='exact'):
    stop();assert arm in ARMS
    adapted=local(objective.adapted,task=task if arm=='margin' else objective.task)
    forward=local(project.run,objective=SimpleNamespace(adapted=adapted))
    variant=local(ctx.run,project=SimpleNamespace(run=forward,mixture=project.mixture))
    result=variant(p,w,'cue',proj,batch,True,grad=grad,mode=mode)
    assert ctx.project is project and project.objective is objective and objective.task is not task
    return result


def history(seed,cue):
    k=f'{seed}-cue-c{cue}/trace.json.gz';root=CTX/'results'
    raw=(root/k).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==json.loads((root/'records.json').read_bytes())[k]
    return json.loads(gzip.decompress(raw))
