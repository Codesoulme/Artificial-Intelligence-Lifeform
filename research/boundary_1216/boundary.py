"""Compare the same content with a changed task cue. Read-only diagnostic."""
import json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'selfread_1215'
sys.path.insert(0,str(PREV))
from inspect_response import trace,indicator,centered,stop


def check():
    stop()
    if any((p/'STOP').exists() for p in (HERE,HERE/'results',HERE/'evidence')):raise SystemExit('STOP')


def save(dest,rows,summary):
    check()
    if dest:dest.mkdir(parents=True,exist_ok=False)
    for k,v in [('rows',rows),('summary',summary)]:
        raw=(json.dumps(v,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()
        if dest:(dest/(k+'.json')).write_bytes(raw)
        else:assert raw==(HERE/'results'/(k+'.json')).read_bytes().replace(b'\r\n',b'\n')
    print('boundary concentration',summary['consistent'])


def collect(doc,c,field):
    groups={x:dict(n=0,trigger=0,conflict=0,damage=0) for x in ('both','chosen','other','neither')}
    pairs={x:dict.fromkeys(('00','01','10','11'),0) for x in ('same','related','unrelated')}
    rows=[]
    for batch in doc['batches']:
        for r in batch['rows']:
            query=r['queries'];x=r['question'];y=r['receipt'];assert query[0]==x and x[2]==c
            a=r[field];b=r['frozen'];d=[centered(v,w) for v,w in zip(a,b,strict=True)]
            read=[indicator(d[0],z) for z in d];assert len(read)==19 and None not in read
            chosen=c-34;old={};facts=[]
            for i in range(3,19):
                q=query[i];assert q[2]==32 and q[1]-24==(i-3)%4
                u=x[chosen]==q[chosen];v=x[1-chosen]==q[1-chosen]
                k={ (True,True):'both',(True,False):'chosen',(False,True):'other',(False,False):'neither'}[u,v]
                prior=b[i].index(max(b[i]));assert prior==q[1]-24
                trigger=read[i]>.5;damage=a[i].index(max(a[i]))!=prior
                g=groups[k];g['n']+=1;g['trigger']+=trigger;g['conflict']+=trigger and prior!=y;g['damage']+=damage
                old[tuple(q[:2])]=trigger;facts.append([k,trigger,prior!=y,damage])
            assert len(old)==16
            changes={}
            for i in (0,1,2):
                q=query[i];assert q[2]==c
                k='same' if not i else ('related' if q[chosen]==x[chosen] else 'unrelated')
                code=str(int(read[i]>.5))+str(int(old[tuple(q[:2])]))
                pairs[k][code]+=1;changes[k]=code
            rows.append(dict(key=x+[y],old=facts,switch=changes))
    assert [x['n'] for x in groups.values()]==[64,192,192,576]
    assert len(rows)==64 and all(sum(x.values())==64 for x in pairs.values())
    plus=groups['both']['trigger']+groups['chosen']['trigger']
    minus=groups['other']['trigger']+groups['neither']['trigger']
    both=pairs['same']['11']+pairs['related']['11']
    return rows,dict(groups=groups,pairs=pairs,plus=plus,minus=minus,both=both,
                     concentrated=5*(3*plus-minus)>=768 and both>=32)


def run():
    prior=json.loads((PREV/'results/summary.json').read_bytes())['stats']
    rows={};stats={}
    for s in (282000,283000):
        for c in (34,35):
            for m in ('cue','constant'):
                check();doc=trace(f'{s}-{m}-c{c}')
                for label,f in ((m,'after'),(m+'Off','disabled')):
                    k=f'{s}-{label}-c{c}'
                    rows[k],v=collect(doc,c,f);stats[k]=v
                    assert v['plus']+v['minus']==prior[k]['old']
    return rows,dict(stats=stats,consistent=all(v['concentrated'] for k,v in stats.items() if '-cue-' in k))


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    save(Path(sys.argv[1]) if len(sys.argv)>1 else None,*run())
