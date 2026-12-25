"""Paired diagnostic: mutate feedback in just one channel, compare identical questions."""
import gzip
import hashlib
import json
from pathlib import Path
import sys


def main(dest):
    report = json.loads((dest/'report.json').read_bytes())
    seeds,methods = report['seeds'],report['methods']
    assert seeds==list(range(221000,221128))
    series,examples = {},{}
    with gzip.open(dest/'events.jsonl.gz','rt') as f:
        ws = {s:json.loads(next(f)) for s in seeds}
        for line in f:
            key,s,q,h,bits,_ = json.loads(line)
            series[key,s] = (q,h,bits)
    name = ['n','same_wrong','affected_wrong','rescues','injuries']
    totals = {}
    for mode in ('alternate','random'):
        for arm in ('noise','split','unanimous','both','return'):
            key = mode+'/'+arm
            ref = mode+('/both' if arm=='return' else '/keep')
            data = {k:{m:[0]*5 for m in methods} for k in ('primary','own','spill')}
            for s in seeds:
                w = ws[s]
                q,ans,bits = series[key,s]
                base,old,prior = series[ref,s]
                assert q==base
                cut = w['cut']
                onset = cut+(5 if arm=='return' else 0)
                start = onset+(3 if arm=='noise' else 0)
                changes = [j for j in range(29) if ans[j]!=old[j]]
                if arm=='noise':
                    assert changes==[cut]
                for t in range(start,start+8):
                    seen = {int(len(set(w['votes'][j][q[j]]))>1) for j in changes if j+3<=t}
                    if not seen:
                        continue
                    for i,votes in enumerate(w['votes'][t]):
                        kind = int(len(set(votes))>1)
                        role = 'own' if kind in seen else 'spill'
                        majority = sorted(votes)[1]
                        change = arm=='both' or (arm=='split' and kind==1) or (arm=='unanimous' and kind==0)
                        truth = w['keep'][t][i]^int(change)
                        hit = int(truth==majority)
                        for j,m in enumerate(methods):
                            pos = 2*t+kind
                            prior_choice = (prior[j][pos//8]>>(pos%8))&1
                            now_choice = (bits[j][pos//8]>>(pos%8))&1
                            a,b = int(prior_choice!=hit),int(now_choice!=hit)
                            if role=='spill' and m in ('own','latest','bayes','timing'):
                                assert a==b
                            for group in (role,'primary'):
                                row = data[group][m]
                                row[0] += 1
                                row[1] += a
                                row[2] += b
                                row[3] += int(a>b)
                                row[4] += int(a<b)
                            if a!=b and m=='full':
                                tag = key+'/'+role+('/injury' if b else '/rescue')
                                examples.setdefault(tag,dict(seed=s,step=t,address=i,kind=kind,truth=truth,
                                    before=prior_choice,after=now_choice,majority=majority,receipt_changes=[j for j in changes if j+3<=t]))
            for m in methods:
                for i,role in enumerate(('spill','own'),3):
                    v = data[role][m]
                    assert v[0]==report['sizes'][key][i-2] and v[2]==report['totals'][key][m][i]
                    assert v[2]-v[1]==v[4]-v[3]
                assert data['primary'][m]==[a+b for a,b in zip(data['spill'][m],data['own'][m])]
            totals[key] = data
    obj = dict(columns=name,totals=totals,examples=examples,
               source=hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n',b'\n')).hexdigest())
    with (dest/'spill.json').open('x',encoding='utf8',newline='\n') as f:
        f.write(json.dumps(obj,sort_keys=True)+'\n')
    print({k:v['spill']['full'] for k,v in totals.items()})


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    main(Path(sys.argv[1]))
