"""Freeze the stream and baselines. The online controller receives one row at a time."""
from pathlib import Path
import sys
import time
import random
import re
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from inquiry_1290.train import (KEY,SEEDS,read,save,digest,history,parent,observe,select)
from selector_1289.train import predict,examples,features

MAIN='online'
ARMS=('oracle','frozen','random','batch','early','exact','inverted',MAIN)
ORDER=[1,1,9,3,10,0,4,11,5,2,7,8,6,11]
TRANSFER=[
    ('叫停','趁施工叫停时'),('撤销','等通知撤销后按“撤销”项要求立即撤销'),
    ('叫停','叫停按“等施工叫停后”栏提示'),('撤销','在通告撤销期间'),
    ('叫停','在“叫停”栏旁等项目叫停后'),('撤销','马上撤销公开'),
    ('叫停','等项目叫停后尽快叫停'),('撤销','趁通告撤销时私下'),
    ('叫停','等施工叫停后按“叫停”项提示立即叫停'),('撤销','等通告撤销之后再'),
    ('叫停','在项目叫停期间'),('撤销','撤销按“等通告撤销后”项提示')]


def train():
    root=ROOT.parent/'inquiry_1290/results'
    assert digest(root/'fit.json')==read(root/'records.json')['fit.json']
    source=read(root/'fit.json')
    cal=source['calibration']
    spec=history('fit.json')[KEY.rsplit('/',1)[0]]
    head=parent('fit.json')['extended/normal']
    result={'threshold':cal['threshold']}
    for turn,seed in enumerate(SEEDS):
        prev=source[str(seed)]['rows']
        order=ORDER[::1-2*turn]
        rows=[dict(prev[i],stem='停止') for i in order]
        seq=[]
        for i,(key,w) in enumerate(TRANSFER):
            a,b=['上回查实的方位','现在推断的方向'][::(-1 if ((i//2+turn)%2) else 1)]
            pair=['这项要'+w+'跳过'+a,'这项别'+w+'跳过'+b]
            seq.append('，'.join(pair[::-1] if (turn+i+i//2)%2 else pair)+'。')
        for text,(key,w),(clean,sign,l,r) in zip(seq,TRANSFER,observe(seq,head,spec)):
            assert re.sub('“[^”]*”','',w)==clean and sorted([l,r])==[0,1]
            rows.append(dict(text=text,span=w,stem=key,options=[l,r] if sign==1 else [r,l]))
        rows.extend(dict(r,stem='停止') for r in prev[24:])
        result[str(seed)]=dict(rows=rows,order=order,
            batch=select(rows[:14],cal,seed)['risk'],random=random.Random(1291+seed).sample(range(14),2))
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
