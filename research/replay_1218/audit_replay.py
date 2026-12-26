"""Independent lookup by query, using the actual 96 recorded batches."""
import json,sys,math,gzip,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'context_1217/results'
REF=HERE.parent/'projection_1212/results'


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())


def best(x):return max(range(4),key=x.__getitem__)


def sha(p):
    buf=p.read_bytes()
    return hashlib.sha256(buf if p.suffix=='.gz' else buf.replace(b'\r\n',b'\n')).hexdigest()


def verify(root,score):
    trials=0;gaps=[];out={};result={};seenkeys=set()
    for s in (282000,283000):
        for m in ('constant','cue'):
            main=f'{s}-{m}'
            steps=[r for n in (24,48,72,96) for r in read(REF/f'{main}-s{n}/train.json')['records']]
            assert len(steps)==96
            for c in [34,35]:
                if (root/'STOP').exists() or (HERE/'STOP').exists():raise SystemExit('STOP')
                name=f'{main}-c{c}/trace.json.gz'
                assert sha(BASE/name)==read(BASE/'records.json')[name]
                data=read(root/name);base=read(BASE/name)
                assert data['seed']==s and data['arm']==m and data['cue']==c
                assert all(data[k]==base[k] for k in ('shared','gate','projection'))
                hist={(tuple(z['question']),z['receipt']):z for b in base['batches'] for z in b['rows']}
                cases={(tuple(z['source']),z['y']):z for z in data['rows']}
                assert len(cases)==len(data['rows'])==16 and len(hist)==64 and data['gap']<=1e-4
                gaps.append(data['gap']);trials+=len(cases)
                original={};subset=[a for a in steps if a['rows'][0][1][2]==c]
                assert len(subset)==48 and data['step']==subset[0]['step']
                for batch in subset:
                    for i,(src,q,y,_) in enumerate(batch['rows'][:2]):
                        original.setdefault((tuple(q),y,i),[]).append(tuple(src))
                assert len(original)==32 and all(len(v)==3 and len(set(v))==1 for v in original.values())
                for k,z in cases.items():
                    assert z['initial']==hist[k]['initial']
                    assert z['on']['state']==hist[k]['updated']!=hist[k]['disabledState']==z['off']['state']
                    assert len(z['questions'])==2
                    for q in z['questions']:assert any([k[0]]*3==original.get((tuple(q),k[1],i)) for i in (0,1))
                for lab,field,channel in [(m,'after','on'),(m+'Off','disabled','off')]:
                    key=f'{s}-{lab}-c{c}';seenkeys.add(key)
                    for i,(src,q,y,_) in enumerate(subset[0]['rows'][:2]):
                        z=cases[tuple(src),y];pred=z[channel]['scores'][z['questions'].index(q)]
                        chk=data['check'][channel][i]
                        assert best(chk)==best(pred) and max(abs(a-b) for a,b in zip(pred,chk))<=1e-4
                    computed={};out[key]=computed
                    for a in range(16,20):
                        for b in range(24,28):
                            q=(a,b,c)
                            for y in range(4):
                                seen=(q,y,0) in original
                                for group in (['exact','changed'] if seen else ['held']):
                                    def get(i):
                                        pos=(36-c if not i else c-33)
                                        src=list(q);src[pos-1]^=1 if group=='exact' else 2
                                        if group=='exact':
                                            assert tuple(src)==original[q,y,i][0]
                                            r=cases[tuple(src),y];j=r['questions'].index(list(q))
                                            return src,r['before'][j],r[channel]['scores'][j]
                                        r=hist[tuple(src),y];assert r['queries'][pos]==list(q)
                                        return src,r['frozen'][pos],r[field][pos]
                                    p,b0,a0=get(0);n,b1,a1=get(1)
                                    j=best(b0);u=best(a0);w=best(a1);assert j==best(b1)
                                    deficit=max(b0)-b0[y];remaining=a0[j]-a0[y];diff=deficit-remaining
                                    r=dict(key=[a,b,c,y],positive=p,negative=n,prior=j,r=u,u=w,gap=deficit,change=diff,
                                        miss=y!=j,short=y!=j and 0<remaining<deficit,other=y!=j and remaining<=0 and y!=u,
                                        flat=y!=j and remaining>=deficit,retained=y==j and w==j,repeated=w==y,
                                        adopted=u==y,passed=u==y and w!=y)
                                    computed.setdefault(group,[]).append(r)
                    result[key]={}
                    for g,rows in computed.items():
                        reference=score['rows'][key][g]
                        for x,z in zip(rows,reference,strict=True):
                            assert x.keys()==z.keys()
                            for k,v in x.items():
                                if k=='change':assert abs(v-z[k])<1e-12
                                else:assert v==z[k]
                        totals={k:sum(1 for r in rows if r[k]) for k in ('miss','short','other','flat','retained','repeated','adopted','passed')}
                        for k in ('gap','change'):
                            values=sorted(r[k] for r in rows if r['miss']);mid=len(values)//2
                            totals[k]=(values[mid]+values[mid-1])/2
                        for k,v in totals.items():assert abs(v-score['stats'][key][g][k])<1e-12
                        result[key][g]=totals
    assert trials==128 and len(seenkeys)==16 and seenkeys==score['stats'].keys()==score['rows'].keys()
    for lab in ('cue','constant','cueOff','constantOff'):
        cases=[result[f'{s}-{lab}-c{c}'] for s in (282000,283000) for c in (34,35)]
        failed=[r for r in cases if r['exact']['passed']<8]
        assert score['decision'][lab]==dict(fail=len(failed),transfer=len(failed)==0 and min(v['held']['passed'] for v in cases)<24,
            lag=len(failed)>0 and min((r['exact']['short']/r['exact']['miss'] for r in failed),default=0)>=.75)
    return max(gaps)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    root=Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'results'
    for f,digest in read(HERE/'results/sources.json').items():
        p=HERE.parents[1]/f
        if f.startswith('core/') and not p.exists():p=HERE.parents[1]/'github_core'/f
        assert sha(p)==digest,f
    records=read(HERE/'results/records.json');assert len(records)==8
    for k,v in records.items():assert sha(root/k)==v
    print('verified 128 lessons, 1280 paired comparisons, max gap',verify(root,read(HERE/'results/score.json')))
