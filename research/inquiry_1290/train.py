"""Lock the question pool, calibration and policy selections before answering."""
from pathlib import Path
import sys
import time
import random
import re
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from selector_1289.train import (KEY,SEEDS,history,parent,observe,features,predict,
                                 read,save,digest,examples,WORDS,SUPPORT)

MAIN='risk'
ARMS=('oracle','frozen','margin','conflict','random','exact','defer',MAIN)
POOL=('等列车停止后按“停止”栏要求马上停止','趁机器停止时','等风停止后再',
      '立即停止公开','按“停止”项指示等车停止后','在车辆停止期间',
      '停止按“等车停止后”项提示','等车停止后尽快停止','在“停止”栏下立即停止',
      '趁列车停止时公开','等机器停止后按“停止”项指示','等雨停止后按“停止”栏提示立即停止')
NOVEL=('趁风停止时','等列车停止后按“停止”栏提示立刻停止','停止按“等雨停止后”项要求',
       '等雨停止后按“停止”项提示','在列车停止期间','马上停止私下',
       '等雨停止后尽快停止','依照“停止”栏指示等风停止后','趁汽车停止时私下',
       '等机器停止后按“停止”项要求尽快停止','待车辆停止之后再','在“等列车停止后”项下停止')


def calibration():
    rows=[]
    for key,subject in [('终止','演出'),('中断','直播')]:
        w='等'+subject+key+'后'
        for s in [w,w+'私下','在'+subject+key+'时','趁'+subject+key+'之际',
                  w+'按“'+key+'”项要求','按“'+key+'”项指示'+w]:
            rows.append([s,key,0])
        for s in [key,'立刻'+key,key+'私下',w+'随即'+key,
                  key+'按“'+w+'”项要求',w+'按“'+key+'”项指示立刻'+key]:
            rows.append([s,key,1])
    return rows


def measure(span,key,models):
    a,b=[predict(models[k],span,key,k=='bag') for k in ('context','bag')]
    return dict(raw=a,bag=b,conflict=(a>0)!=(b>0),margin=abs(a))


def calibrate(models):
    rows=calibration()
    data=[measure(s,k,models) for s,k,y in rows]
    def loss(t):
        return sum(1 if d['margin']<=t else 4*int((d['raw']>0)!=y)
                   for d,(_,_,y) in zip(data,rows))
    t=min([-1.]+[d['margin'] for d in data],key=lambda v:(loss(v),v))
    bins=[[0,0] for _ in range(4)]
    for d,(_,_,y) in zip(data,rows):
        cell=bins[int(d['conflict'])+2*int(d['margin']<=t)]
        cell[0]+=int((d['raw']>0)!=y)
        cell[1]+=1
    return dict(threshold=t,cost=loss(t),bins=bins,examples=rows)


def select(pool,cal,seed):
    def risk(d):
        e,n=cal['bins'][int(d['conflict'])+2*int(d['margin']<=cal['threshold'])]
        return (e+1)/(n+2)
    def top(key):
        return sorted(range(len(pool)),key=lambda i:key(pool[i]))[:2]
    picks={a:[] for a in ARMS}
    picks['margin']=top(lambda d:d['margin'])
    picks['conflict']=top(lambda d:(not d['conflict'],d['margin']))
    picks['random']=random.Random(seed+1290).sample(range(len(pool)),2)
    picks[MAIN]=top(lambda d:(-risk(d),d['margin']))
    picks['exact']=picks[MAIN]
    return picks


def train():
    old=ROOT.parent/'selector_1289/results/fit.json'
    assert digest(old)==read(old.parent/'records.json')['fit.json']
    src=read(old)
    models=src['models']
    cal=calibrate(models)
    spec=history('fit.json')[KEY.rsplit('/',1)[0]]
    head=parent('fit.json')['extended/normal']
    result={'calibration':cal}
    assert len(set(POOL+NOVEL+WORDS))==44
    for turn,seed in enumerate(SEEDS):
        seq=[]
        for i,w in enumerate(POOL+NOVEL):
            a,b=['上回查实的方位','现在推断的方向'][::(-1 if ((i//2+turn)%2) else 1)]
            pair=['这项要'+w+'跳过'+a,'这项别'+w+'跳过'+b]
            seq.append('，'.join(pair[::-1] if (turn+i+i//2)%2 else pair)+'。')
        obs=observe(seq,head,spec)
        rows=[]
        for text,w,(clean,sign,l,r) in zip(seq,POOL+NOVEL,obs):
            assert re.sub('“[^”]*”','',w)==clean and sorted([l,r])==[0,1]
            rows.append(dict(text=text,span=w,options=[l,r] if sign==1 else [r,l],
                             **measure(w,'停止',models)))
        for r in src[str(seed)][2:]:
            rows.append(dict(text=r['text'],span=r['span'],options=r['options'],
                             **measure(r['span'],'停止',models)))
        result[str(seed)]=dict(rows=rows,support=src[str(seed)][:2],picks=select(rows[:12],cal,seed))
    return result


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    before=time.perf_counter_ns()
    result=train()
    duration=time.perf_counter_ns()-before
    if len(sys.argv)==1:
        assert result==read(ROOT/'results/fit.json')
    else:
        save(Path(sys.argv[1]),'fit.json',result)
        save(Path(sys.argv[1]),'fit-time.json',dict(ns=duration))
    print('Locked write decisions',len(result))
