"""Reconcile the entire prior timeline including the variable tail beyond eight steps."""
import gzip
import hashlib
import json
import sys
from pathlib import Path
from audit import PRIOR,record,scalar,short,code


def main(dest):
    r = json.loads((dest/'report.json').read_bytes())
    fit = r['fit']
    ledger = {phase:[0]*5 for phase in ('pre','pulse','blind','other','one','several','tail_pending','tail_one','tail_several')}
    with gzip.open(PRIOR/'results/events.jsonl.gz','rt') as f:
        worlds = {s:json.loads(next(f)) for s in range(218000,218128)}
        for line in f:
            prefix,s,q,ans,codes,preds = json.loads(line)
            if prefix!='alternate/return':
                continue
            w = worlds[s]
            cut = w['cut']
            end = cut+5
            selected = [record(row[j])[0] for row,j in zip(w['votes'],q)]
            for t,row in enumerate(w['votes']):
                for j,v in enumerate(row):
                    c,m = record(v)
                    relevant = [u for u in range(t-2) if selected[u]==c]
                    bits = [ans[u] for u in relevant[-4:]]
                    assert code(bits)==codes[t][c]
                    fresh = sum(u>=end for u in relevant)
                    if t<cut:
                        phase = 'pre'
                    elif t<end:
                        phase = 'pulse'
                    elif t>=end+8:
                        phase = 'tail_'+('pending','one','several')[min(2,fresh)]
                    elif t<end+3:
                        phase = 'blind'
                    elif fresh==0:
                        phase = 'other'
                    else:
                        phase = 'one' if fresh==1 else 'several'
                    target = int(m==w['truth']['return'][t][j])
                    x = scalar(fit['locked']['weights'],c,bits)>=0
                    y = scalar(fit['locked_short']['weights'],c,short(bits))>=0
                    assert x==(preds['rnn'][1][t][j]==m)
                    a,b = x!=target,y!=target
                    for i,value in enumerate([1,a,b,a and not b,b and not a]):
                        ledger[phase][i] += int(value)
    rows = list(ledger.values())
    assert rows[:6]+[list(map(sum,zip(*rows[6:])))]==r['retro']['totals']
    proof = json.loads((dest/'alias.json').read_bytes())
    # A fixed key picks a single polarity. Summing the cheaper cost per key is exact.
    for scenario in proof['bounds'].values():
        for scope,counts in [('single','counts'),('joint','joint_counts')]:
            result = scenario[scope]
            w = result['weights']
            score = 0
            for rows in proof[counts].values():
                yes = sum(n*pair[1] for n,pair in zip(w,rows))
                no = sum(n*pair[0] for n,pair in zip(w,rows))
                score += min(yes,no)
            assert score==result['minimum'] and score-sum(n*v for n,v in zip(w,scenario['target']))==result['gap']
    data = dict(ledger=ledger,source=hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n',b'\n')).hexdigest())
    with (dest/'tail.json').open('x',encoding='utf8',newline='\n') as f:
        f.write(json.dumps(data,sort_keys=True)+'\n')
    print(ledger)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    main(Path(sys.argv[1]))
