"""Read-only accounting of action timing and changed decisions on identical receipts."""
import json,gzip,argparse
from pathlib import Path
from collections import Counter


def inspect(root):
    audit=json.loads((root/'audit.json').read_bytes());events=audit['events'];arms=audit['totals']
    change={'change','brief','noiseChange','noiseBrief'};constant={'constant','noiseConstant'}
    forced=('full','fixed','shift','random','greedy');hist={m:Counter() for m in forced};swaps={}
    for group in ('base','relations','new','extra','cross','renew'):
        data=json.loads(gzip.decompress((root/(group+'.json.gz')).read_bytes()))
        for arm,block in data.items():
            logs=block['log'];e=events.get(arm);n=len(audit['seeds']);index=audit['methods'].index('full')
            for m in forced:
                for seq in logs[m]:
                    for t in range(0,16,4):
                        counts=[r[0].bit_count() for r in seq[t:t+4]]
                        assert sorted(counts)==[0,1,1,2]
                        hist[m][(counts.index(2)+1,counts.index(0)+1)]+=1
            for i,(full,raw) in enumerate(zip(logs['full'],logs['raw'],strict=True)):
                last=-3
                for t,(x,y) in enumerate(zip(full,raw,strict=True)):
                    assert x[0]==y[0] and x[3:]==y[3:]
                    parts=['all',arm]
                    if arm in change:
                        if e['start'][i]<=t<e['first'][index][i]:parts.append('beforePair')
                        if e['start'][i]<=t<e['start'][i]+2:parts.append('two')
                        if t>=e['start'][i]:parts.append('post')
                    if arm in constant:parts.append('constantPair')
                    if t-last==1:assert x==y
                    for part in parts:
                        row=swaps.setdefault(part,Counter());row['delay']+=x[1]-y[1]
                        row['stop']+=(x[2]&~y[2]).bit_count();row['answer']+=(y[2]&~x[2]).bit_count()
                    if x[0]==3:last=t
            r=swaps[arm];diff=lambda field:arms[arm]['full'][field]-arms[arm]['raw'][field]
            assert r['stop']-r['answer']==diff('pause') and r['delay']==diff('wait')
            assert -r['stop']<=diff('wrong')<=r['answer'] and diff('missed')==0
            assert diff('cost')==100*diff('wrong')+25*diff('pause')+diff('wait')
    assert hist['full']==hist['shift'] and all(sum(v.values())==4*n*len(arms) for v in hist.values())
    return hist,swaps


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser();cli.add_argument('--results',type=Path,default=Path(__file__).resolve().parent/'results')
    hist,swaps=inspect(cli.parse_args().results)
    for method,counts in hist.items():print(method,counts)
    for key in ('all','beforePair','two','post','constantPair'):print(key,swaps.get(key,{}))
