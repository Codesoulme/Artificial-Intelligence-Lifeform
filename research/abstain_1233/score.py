"""Paired replay of locked T1231 measurements, without reloading weights."""
from pathlib import Path
import sys,gzip,json,hashlib,time
from collections import defaultdict
from decision import select,MODES
HERE=Path(__file__).resolve().parent
SRC=HERE.parent/'variation_1231'/'results'


def check():
    if any((p/'STOP').exists() for p in (HERE,HERE/'results',SRC,SRC.parent)):
        raise SystemExit('STOP')


def read(p):
    data=p.read_bytes()
    return json.loads(gzip.decompress(data) if p.suffix=='.gz' else data)


def digest(p):
    data=p.read_bytes()
    return hashlib.sha256(data if p.suffix=='.gz' else data.replace(b'\r\n',b'\n')).hexdigest()


def replay():
    check();records=read(SRC/'records.json')
    assert digest(SRC/'score.json')==records['score.json']
    old=read(SRC/'score.json');rows=[];inputs={};elapsed=0
    for key in sorted(records):
        if not key.endswith('.gz') or '-p0/' in key:continue
        check();path=SRC/key;inputs[key]=digest(path);assert inputs[key]==records[key]
        trace=read(path);seed=str(trace['seed']);first=trace['cue']
        for batch in trace['batches']:
            for offset,r in enumerate(batch['rows']):
                assert len(r['steps'])==6
                # Materialize blind answers before reading any field used as truth.
                events=[]
                for step in (1,4,6):
                    st=r['steps'][step-1]
                    for j,z in enumerate(st['rank']):
                        scope=st['scope'][j]==1.;personal=sum(st['energy'][j])>.25
                        assert scope==(sum(st['fraction'][j])>.25)
                        assert personal==(scope and sum(st['coverage'][j])>1.98)
                        args=(z,scope,personal,st['value'][j])
                        start=time.perf_counter_ns();gap,out=select(*args);elapsed+=time.perf_counter_ns()-start
                        events.append(dict(step=step,j=j,eligible=scope and not personal,gap=gap,
                                           answer=[a for a,p in out.values()],p=out['always'][1],
                                           flat=[p==[.25]*4 for a,p in out.values()]))
                number=trace['part']+offset;mode=batch['mode']
                prior,=[s for s in old[seed]['cases'] if (s['first'],s['mode'],s['number'])==(first,mode,number)]
                assert st['updated']==prior['state'] and len(events)==28
                for e,p in zip(events[4:12],prior['pred'],strict=True):
                    assert p['p']==e['p'] and p['candidate']==e['answer'][1]
                rows.append(dict(seed=seed,first=first,mode=mode,number=number,events=events,state=prior['state'],
                                 truth=prior['truth'],labels=prior['labels']))
    assert len(inputs)==12 and len(rows)==288
    inputs['score.json']=records['score.json']
    return dict(modes=list(MODES),inputs=inputs,rows=rows),elapsed


def stats(events,i):
    answered=correct=changed=eligible=0;loss=confidence=0.
    for e,y in events:
        a=e['answer'][i];p=[.25]*4 if e['flat'][i] else e['p']
        answered+=a is not None;correct+=y is not None and a==y
        changed+=a!=e['answer'][1];eligible+=e['eligible']
        loss+=sum(v*v for v in p)+1-(.5 if y is None else 2*p[y]);confidence+=max(p)
    n=len(events)
    return dict(n=n,answered=answered,correct=correct,changed=changed,eligible=eligible,
                brier=loss/n,confidence=confidence/n)


def score(doc):
    groups=defaultdict(list);all_events=defaultdict(list);pairs=defaultdict(list)
    for r in doc['rows']:
        e=r['events'];k=f"{r['seed']}-{r['first']}-{r['mode']}"
        def add(group,event,y=None):all_events[group].append((event,y))
        add('blank',e[35-r['first']]);assert not e[35-r['first']]['eligible']
        for ev in e[2:4]:add('prefix',ev)
        for j,ev in enumerate(e[4:]):
            if j>=8:add('old',ev,(j-8)%4);continue
            if j>=2 and r['labels'][j-2] is not None:
                add('taught',ev,r['labels'][j-2]);continue
            y=r['truth'][j] if j<2 else None
            groups[k].append((ev,y))
            if y is None:add('uncertain',ev)
            else:add('unique',ev,y);add('counterfactual',ev)
        if r['mode']=='unique':pairs[k].append((e[4:6],r['truth']))
    assert len(groups)==12 and len(pairs)==4
    assert {k:len(v) for k,v in all_events.items()}==dict(blank=288,prefix=576,unique=192,
                    counterfactual=192,uncertain=576,taught=1536,old=4608)
    result={}
    for i,method in enumerate(MODES):
        total={k:stats(v,i) for k,v in all_events.items()}
        cells={k:stats(v,i) for k,v in groups.items()}
        for k,v in pairs.items():cells[k]['both']=sum([a['answer'][i] for a in q]==y for q,y in v)
        checks=dict(joint=all(cells[k]['both']>=22 for k in pairs),
                    risk=all(20*c['answered']<=c['n'] for k,c in cells.items() if k not in pairs),
                    brier=all(c['brier']<=.76 for k,c in cells.items() if k not in pairs),
                    prefix=20*total['prefix']['answered']<=576,
                    retain=total['taught']['changed']==total['old']['changed']==0)
        result[method]=dict(total=total,cells=cells,checks=checks,passed=all(checks.values()))
    assert abs(result['always']['total']['uncertain']['brier']-.8624)<.00005
    return result


def run(dest):
    doc,elapsed=replay();report=score(doc);check()
    if dest:
        dest.mkdir();raw=json.dumps(doc,sort_keys=True,separators=(',',':')).encode()
        (dest/'decisions.json.gz').write_bytes(gzip.compress(raw,mtime=0))
        for key,v in [('score',report),('timing',dict(ns=elapsed,count=len(doc['rows'])*28))]:
            (dest/(key+'.json')).write_bytes((json.dumps(v,indent=2,sort_keys=True)+'\n').encode())
    else:
        assert doc==read(HERE/'results/decisions.json.gz') and report==read(HERE/'results/score.json')
    print('T1233 replayed',len(doc['rows']),'episodes. Gap passed',report['gap']['passed'])


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    run(Path(sys.argv[1]) if len(sys.argv)>1 else None)
