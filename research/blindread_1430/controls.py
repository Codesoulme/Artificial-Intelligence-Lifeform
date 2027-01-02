"""Reconstruct schedules, majority failures and actual prefix differences. Run from any directory."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from stateonly_1420.train import read
from majority_1425 import train as majority
from equalbudget_1427 import train as equal
from expand_1428 import train as expand
from extend288_1429 import train as extend


def main():
    prefixes,channels,voting = {},{},{}
    for seed in (282000,283000):
        streams = {n:src.candidates(seed) for n,src in [(1427,equal),(1428,expand),(1429,extend)]}
        for n,m in ((1427,1428),(1428,1429),(1427,1429)):
            roles,obs = streams[n]
            new,other = streams[m]
            count = len(roles)
            prefixes[f'{seed}/{n}-{m}'] = dict(rounds=count,
                same_roles=int((roles==new[:count]).all(-1).sum()),total=int(roles.size//4),
                same_obs=bool(np.array_equal(obs,other[:count])))
        for n,src in ((1427,equal),(1428,expand),(1429,extend)):
            for c in ('d2','d4','d8'):
                damaged,_ = src.channel(seed,c,0)
                per_lane = damaged.reshape(-1,96,16).sum(1)
                assert (per_lane.sum(0)==src.DAMAGED[c]).all()
                channels[f'{n}/{seed}/{c}'] = per_lane.tolist()
        for c in ('d2','d4','d8'):
            for j in range(2):
                damaged,delta = majority.channel(seed,c,j)
                doc = read(majority.ROOT/'results'/f'{seed}-{c}-{j}-triple.json.gz')
                received = np.array(doc['slot_feedback'])
                original = (received-delta.reshape(32,3,16).transpose(0,2,1))%4
                assert (original==original[:,:,:1]).all()
                applied = np.asarray(doc['applied'])
                bad = (applied!=-1)&(applied!=original[:,:,0])
                counts = damaged.reshape(32,3,16).sum(1)
                voting[f'{seed}/{c}/{j}'] = dict(damaged=int((counts>0).sum()),
                    disagree=int((np.ptp(received,axis=2)>0).sum()),abstain=int((applied==-1).sum()),
                    wrong=int(bad.sum()),wrong_with_exactly_two=int((bad&(counts==2)).sum()))
    return dict(prefixes=prefixes,channels=channels,voting=voting)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    print(json.dumps(main(),ensure_ascii=False,sort_keys=True,indent=2))
