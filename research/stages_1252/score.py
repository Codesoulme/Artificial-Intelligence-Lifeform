"""T1252. A prior, B removal, C direct one-shot, D removal then write."""
from pathlib import Path
from collections import defaultdict
import gzip, hashlib, json, sys, time

HERE = Path(__file__).resolve().parent
def pick(x):return x.index(max(x))


def read(p):
    raw = p.read_bytes()
    return json.loads(gzip.decompress(raw) if p.suffix=='.gz' else raw)


def digest(p):
    raw = p.read_bytes()
    return hashlib.sha256(raw if p.suffix=='.gz' else raw.replace(b'\r\n',b'\n')).hexdigest()


def decode(s,local):
    personal = [sum(v)>1.98 and (local or on>.5) for v,on in zip(s['coverage'],s['scope'],strict=True)]
    choices = []
    for i,active in enumerate(personal):
        u,v = s['score'][i]
        choices.append(pick([x+y for x,y in zip(u,v)]) if active else pick(s['rank'][i]))
    targets = []
    for j in (0,1):
        idx = range(2+3*j,5+3*j)
        ready = s['scope'][j]>.5 and not personal[j] and all(personal[i] for i in idx)
        distinct = len({choices[i] for i in idx})==3
        targets.append(dict(raw=choices[j],covered=ready,distinct=distinct,
                            answer=choices[j] if ready and distinct else None))
    return dict(state=s['state'], targets=targets, active=personal, protected=choices[2:])




SOURCE=HERE.parent/'successive_1250/results'


def extract(state,labels):
    z=decode(state,True);z['margins']=[];z['layers']=[]
    for j,y in enumerate(labels):
        x,v=state['score'][2+j];mean=[(a+b)/2 for a,b in zip(x,v,strict=True)]
        z['layers'].append([pick(x),pick(v)])
        z['margins'].append([p[y]-max(m for k,m in enumerate(p) if k!=y) for p in (x,v,mean)])
    return z


def replay(features=HERE/'results'):
    manifest=read(SOURCE/'records.json')
    assert all(digest(SOURCE/k)==d for k,d in manifest.items() if k.endswith('.gz'))
    ref=read(SOURCE/'decisions.json.gz');rows={}
    for seed in (282000,283000):
        for cue in (34,35):
            for mode in ('original','clear'):
                key=f'{seed}-c{cue}-{mode}.json.gz'
                old=read(SOURCE/key);trial=read(features/key)
                for k in ('seed','first','mode','identity','extra','projection','personalBytes','questions'):
                    assert old[k]==trial[k]
                for n,(base,cur) in enumerate(zip(old['rows'],trial['rows'],strict=True)):
                    assert base['initial']==cur['initial']
                    for j,(u,v) in enumerate(zip(base['steps'],cur['steps'],strict=True)):
                        assert all(u[k]==v[k] for k in ('item','receipt','pre','native','prepared','projection'))
                        assert v['end']==u['read']['state']
                        if j<6:continue
                        name=f'{seed}-{cue}-{n:02}-{j+1}';item=u['item'];r=ref[name]
                        assert r['slot']==item and u['receipt']==r['labels'][item]
                        states=[base['steps'][j-1]['read'],v['removed'],v['direct'],u['read']]
                        assert states[1]['state']==u['prepared'] and len({s['state'] for s in states})==4
                        views={k:extract(s,r['labels']) for k,s in zip('ABCD',states)}
                        assert all(views['D'][k]==r['arms'][mode+'_local'][k] for k in ('protected','targets','active','state'))
                        gold=[x['gold'] for x in r['table']];assert None not in gold
                        rows[name+'-'+mode]=dict(labels=r['labels'],slot=item,gold=gold,views=views)
    assert len(rows)==576
    return rows


FIELDS=('n prior new erase write transient directNew both onlyD CnewErr DnewErr Cold Dold Croute Droute '
        'Cchanged Cother Dchanged Dother Craw Draw Dclean otherRankNew otherRankErase otherRankWrite '
        'L2erase L4erase L2write L4write').split()


def score(rows):
    cells=defaultdict(lambda:defaultdict(lambda:dict.fromkeys(FIELDS,0)))
    for name,r in rows.items():
        seed,cue,n,t,mode=name.split('-');i=r['slot'];ys=r['labels'];v=r['views']
        def add(field,value=1,j=None):
            for g in ['all',seed,'step'+t,seed+'-'+cue]+([] if j==None else ['same' if i//3==j//3 else 'other']):
                cells[g][mode][field]+=int(value)
        add('n')
        for j,y in enumerate(ys):
            if i==j:continue
            a,b,c,d=[v[k]['protected'][j]!=y for k in 'ABCD']
            for field,z in dict(prior=True,new=not a and d,erase=not a and b and d,write=not a and not b and d,
                transient=not a and b and not d,directNew=not a and c,both=not a and c and d,onlyD=not a and not c and d).items():add(field,z,j)
            if not a and d:
                for l,layer in enumerate(('L2','L4')):
                    p,q,final=[v[k]['margins'][j][l] for k in 'ABD']
                    add(layer+'erase',q<p,j);add(layer+'write',final<q,j)
        for k in 'CD':
            s=v[k];p=s['protected'];add(k+'newErr',p[i]!=ys[i]);add(k+'old',sum(x!=m%4 for m,x in enumerate(p[6:])))
            add(k+'route',sum(x!=(2<=m<8) for m,x in enumerate(s['active'])))
            for side,y in enumerate(r['gold']):
                q=s['targets'][side];add(k+('changed' if i//3==side else 'other'),q['answer']!=y)
                add(k+'raw',q['raw']!=y);start=3*side
                if k=='D':add('Dclean',q['raw']!=y and p[start:start+3]==ys[start:start+3])
        side=1-i//3;y=r['gold'][side]
        a,b,d=[v[k]['targets'][side]['raw']!=y for k in 'ABD']
        add('otherRankNew',not a and d);add('otherRankErase',not a and b and d);add('otherRankWrite',not a and not b and d)
    primary=cells['all']['clear'];assert primary['new']==11
    return dict(cells={g:dict(z) for g,z in cells.items()},
        priority='erase' if primary['erase']>=8 else 'write' if primary['write']>=8 else 'both')


if __name__ == '__main__':
    if not __debug__:raise SystemExit('enable assertions')
    start = time.perf_counter_ns(); rows = replay(Path(sys.argv[2]) if len(sys.argv)>2 else HERE/'results'); doc = score(rows)
    timing = dict(count=len(rows),ns=time.perf_counter_ns()-start)
    if len(sys.argv)==1:
        dst = HERE/'results'
        assert read(dst/'score.json') == doc and read(dst/'decisions.json.gz') == rows
        assert all(digest(dst/k)==v for k,v in read(dst/'records.json').items())
    else:
        dst = Path(sys.argv[1]); dst.mkdir(exist_ok=True)
        for k,v in [('score.json',doc),('decisions.json.gz',rows),('timing.json',timing)]:
            raw = (json.dumps(v,sort_keys=True,indent=2)+'\n').encode()
            with (dst/k).open('xb') as f:
                f.write(gzip.compress(raw,mtime=0) if k.endswith('.gz') else raw)
    print('Replayed',len(rows),'paired updates. Diagnostic priority:',doc['priority'])
