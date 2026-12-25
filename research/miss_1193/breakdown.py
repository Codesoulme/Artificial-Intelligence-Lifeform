"""Read only the saved action logs. Split differences by realized verification count."""
import gzip
import json
from pathlib import Path
from collections import defaultdict


def metrics(step):
    chosen,wait,pause,left,right=step
    assert 0<=chosen<=3 and 0<=pause<=3 and not pause&chosen
    assert [left!=-1,right!=-1]==[bool(chosen&1),bool(chosen&2)]
    n=chosen.bit_count()
    return n,sum(max(0,v) for v in (left,right)),pause.bit_count(),wait


def summarize(root):
    audit=json.loads((root/'audit.json').read_bytes())
    counts=defaultdict(lambda:[0]*5)
    for group in ('base','relations','new','extra'):
        data=json.loads(gzip.decompress((root/f'{group}.json.gz').read_bytes()))
        for arm,log in data.items():
            for primary,original in zip(log['adaptive'],log['old'],strict=True):
                assert len(primary)==len(original)==16
                for p,q in zip(primary,original,strict=True):
                    m,hit,pause,wait=metrics(p);n,base,other,delay=metrics(q)
                    diff=[1,m-n,hit-base,pause-other,wait-delay]
                    row=counts[n,m,'same' if p[0]==q[0] else 'different']
                    for i,value in enumerate(diff):row[i]+=value
    totals=audit['totals']
    def delta(k):return sum(v['adaptive'][k]-v['old'][k] for v in totals.values())
    assert [sum(col) for col in zip(*counts.values())]==[len(audit['seeds'])*16*len(totals),0,-delta('missed'),delta('pause'),delta('wait')]
    return dict(sorted(counts.items()))


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    print('old new checked_set steps checks_delta verified_true_delta pauses_delta waits_delta')
    for pair,row in summarize(Path(__file__).resolve().parent/'results').items():print(*pair,*row)
