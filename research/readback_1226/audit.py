"""Independent descending sweep. All tied energies enter together."""
from pathlib import Path
from itertools import groupby
import sys,gzip,json
HERE=Path(__file__).resolve().parent
REF=HERE.parent/'rank_1225/results'


def read(path):
    buf=path.read_bytes()
    return json.loads(gzip.decompress(buf) if path.suffix=='.gz' else buf)


def audit(root):
    groups=read(root/'cases.json.gz');report=read(root/'report.json')
    assert len(groups)==len(report)==8
    events=[];seen=set()
    for file in REF.glob('*-p*/trace.json.gz'):
        if file.parent.name.endswith('-p0'):continue
        d=read(file)
        for b in d['batches']:
            key=f"{d['seed']}-{d['cue']}-{b['mode']}"
            index={tuple(x['ys']):x for x in groups[key]}
            for row in b['rows']:
                ys=tuple(row['labels']);item=index[ys];s=row['steps'][2]
                assert (key,ys) not in seen;seen.add((key,ys))
                assert item['state']==s['updated']
                assert item['e']==[(a+z)*.5 for a,z in s['energy']]
                for j,v in enumerate(item['e']):
                    ok=False
                    if j in (1,2,3):
                        for k,x in [('native','after'),('actual','rank'),('delta','after')]:
                            pred=max(range(4),key=lambda i:s[x][j][i]-(s['before'][j][i] if k=='delta' else 0))
                            assert pred==item[k][j-1]
                        ok=pred==ys[j-1]
                    events.append((v,key,j,ok))
    assert len(seen)==512 and len(events)==10752
    for k,rows in groups.items():
        for field in ('delta','actual','native'):
            assert report[k][field]==[sum(x==y for x,y in zip(a,b)) for a,b in zip(zip(*(x[field] for x in rows)),zip(*(x['ys'] for x in rows)))]
        normal=k.endswith('normal')
        assert report[k]['actual']==read(REF/'score.json')[k.rsplit('-',1)[0]]['damage']['normal' if normal else 'reverse']['recall']
        assert report[k]['above']==sum(all(e>r['e'][0] for e in r['e'][1:4]) for r in rows)
        for i,v in enumerate(report[k]['lost']):
            assert v==sum(a['actual'][i]!=a['ys'][i]==a['delta'][i] and a['e'][i+1]<=.5 for a in rows)
    def sweep(subset,limit,field):
        counts={k:[0]*9 for k in subset}
        for cut,block in groupby(sorted((e for e in events if e[1] in counts),reverse=True),lambda e:e[0]):
            nxt={k:v.copy() for k,v in counts.items()}
            for _,k,j,ok in block:
                if 1<=j<=3:nxt[k][j-1]+=1;nxt[k][j+2]+=int(ok)
                else:nxt[k][6 if j==0 else 7 if j==4 else 8]+=1
            if any(v[6]>limit or v[7] or v[8] for v in nxt.values()):break
            counts=nxt
        for k,v in counts.items():
            assert report[k][field]==dict(cut=cut,seen=v[:3],correct=v[3:6],unseen=v[6],cross=v[7],old=v[8])
    for n in (0,6):
        sweep(groups,n,'shared'+str(n))
        for k in groups:sweep([k],n,'local'+str(n))
    return dict(groups=len(groups),episodes=len(seen),events=len(events),sweeps=18)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    if len(sys.argv)==1:assert audit(HERE/'results')==read(HERE/'results/check.json')
    else:
        d=Path(sys.argv[1]);res=audit(Path(sys.argv[2]));d.mkdir()
        (d/'check.json').write_bytes((json.dumps(res,sort_keys=True)+'\n').encode())
    print('Validated all gates and paired observations')
