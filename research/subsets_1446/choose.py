"""Resolve competing readout edits using observed answers only."""
from pathlib import Path
import json
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from peers_1444.repair import reader, repair


def resolve(req):
    evidence = repair(req)
    public,state = req['public'],req['state']
    base = (np.array(public['bank'])@state['matrix']).argmax(-1).reshape(16,4,8)
    peers = np.array(evidence['decisions']['peers'])
    skip = np.array(evidence['discard'][1])
    weights = np.array(public['weights'])
    vocab = {s:i+1 for i,s in enumerate(public['tokens'])}
    actions = {k:np.full_like(peers,-1) for k in ('sparse','dense')}
    trials = []
    for i in np.where((peers>=0).any((1,2)))[0]:
        parsed = []
        for t,line in enumerate(req['questions']):
            if not skip[t,i]:
                selected = reader.select(line[i],weights,vocab)
                role = reader.indices(state['names'][i],selected,False)
                assert min(role)>=0
                parsed.append((t,*role))
        for room in np.where((peers[i]>=0).any(1))[0]:
            positions = np.flatnonzero(peers[i,room]>=0).tolist()
            scores = []
            for mask in range(1<<len(positions)):
                row = base[i,room].copy()
                for bit,k in enumerate(positions):
                    if mask & (1<<bit):
                        row[k] = peers[i,room,k]
                correct = 0
                for t,r,lamp,off,on in parsed:
                    if r==room:
                        x = req['obs'][t][i]
                        pan = on if x[4+row[4+lamp]] else off
                        correct += int(x[row[pan]]==req['reply'][t][i])
                scores.append(correct)
            best = [m for m,z in enumerate(scores) if z==max(scores)]
            selected = {}
            for method,reduce in [('sparse',min),('dense',max)]:
                size = reduce(m.bit_count() for m in best)
                winners = [m for m in best if m.bit_count()==size]
                selected[method] = winners[0] if len(winners)==1 else 0
                for bit,k in enumerate(positions):
                    if selected[method] & (1<<bit):
                        actions[method][i,room,k] = peers[i,room,k]
            trials.append(dict(lane=int(i),room=int(room),positions=positions,hits=scores,selected=selected))
    return dict(evidence=evidence,trials=trials,actions={k:v.tolist() for k,v in actions.items()})


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    for line in sys.stdin.buffer:
        print(json.dumps(resolve(json.loads(line)),separators=(',',':')),flush=True)
