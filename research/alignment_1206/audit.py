"""Independent audit using archived T1203b records and a query-indexed join."""
import argparse,gzip,json,math
from hashlib import sha256
from statistics import median
from pathlib import Path

HERE=Path(__file__).resolve().parent
STORE=HERE/'results'
PREV=HERE.parent/'exclusion_1203/results'
MODES=('native','tied','shuffle')


def load(path):
    b=path.read_bytes()
    return json.loads(gzip.decompress(b) if path.suffix=='.gz' else b)


def equal(a,b):
    assert type(a)==type(b),(type(a),type(b))
    if isinstance(a,dict):
        assert a.keys()==b.keys(),a.keys()^b.keys()
        for k,v in a.items():equal(v,b[k])
    elif isinstance(a,list):
        for u,v in zip(a,b,strict=True):equal(u,v)
    elif isinstance(a,float):assert math.isclose(a,b,abs_tol=1e-10,rel_tol=1e-10),(a,b)
    else:assert a==b,(a,b)


def best(z):
    assert len(z)==4 and all(map(math.isfinite,z))
    return max(range(4),key=z.__getitem__)


def error(a,b):
    assert best(a)==best(b)
    return max(abs(u-v) for u,v in zip(a,b))


def distance(a,b):
    assert len(a)==len(b)==64 and all(map(math.isfinite,a+b))
    return max(abs(u-v) for u,v in zip(a,b))


def angle(x,y):
    # Cosine via squared chord distance of normalized vectors.
    a,b=math.hypot(*x),math.hypot(*y)
    return 1-sum((u/a-v/b)**2 for u,v in zip(x,y,strict=True))/2


def examine(root,stem,cue):
    key=f'{stem}-c{cue}';old=load(PREV/key/'trace.json.gz')
    orig=[r for t in old['batches'] for r in t['rows']]
    traces={m:load(root/(key+'-'+m)/'trace.json.gz') for m in MODES}
    tables={};summary={};perm=[(17*z+7)%64 for z in range(64)]
    assert len(orig)==64 and all(len(d['rows'])==64 for d in traces.values())
    assert len({d['writer'] for d in traces.values()})==3
    for m,d in traces.items():
        assert (d['key'],d['arm'],d['shared'],d['bytes'])==(key,m,old['shared'],131072)
        assert (d['writer']==d['shared'])==(m=='native')
        assert d['relative']==traces['native']['relative'] and len(d['gaps'])==len(d['errors'])==8
        assert all(math.isfinite(v) and 0<=v<=.0001 for v in d['gaps']+d['errors'])
        n0=n1=lost=fixed=0;entries={};table={};errors=[];gaps=[];stable={}
        for i,(r,ref) in enumerate(zip(d['rows'],orig)):
            s=r['question'];y=r['receipt'];native=traces['native']['rows'][i]
            assert s==[16+i//16,24+i//4%4,cue] and y==i%4
            assert r['initial']!=r['updated']
            for k in ('question','receipt','queries','initial'):assert r[k]==ref[k]
            for k in ('prediction','before'):assert r[k]==native[k]
            if m=='native':assert r['updated']==ref['updated']
            errors.append(error(r['prediction'],ref['prediction']))
            assert len(r['queries'])==len(r['before'])==len(r['after'])==19
            for j,(q,z,v) in enumerate(zip(r['queries'],r['before'],r['after'])):
                errors.append(error(z,ref['frozen'][j]));before=best(z);after=best(v)
                assert stable.setdefault(tuple(q),before)==before
                if m=='native':errors.append(error(v,ref['after'][j]))
                if j>=3:
                    assert q==[16+(j-3)//4,24+(j-3)%4,32]
                    b=before==q[1]-24;a=after==q[1]-24
                    n0+=b;n1+=a;lost+=b and not a;fixed+=a and not b
                elif j:
                    assert q[-1]==cue and sorted(abs(u-v) for u,v in zip(s,q))==[0,0,2]
                    assert q[2-j]==s[2-j]
                    role=int(q[cue-34]!=s[cue-34]);entry=(tuple(q[:2]),y,role);assert entry not in table
                    def gap(scores):return min(scores[y]-scores[z] for z in range(4) if z!=y)
                    record=dict(source=s,before=before,after=after,gain=gap(v)-gap(z))
                    for l in ('2','4'):
                        pos=r['vectors'][l];record[l]={}
                        for phase in ('pre','post'):
                            vec=pos[phase][j-1];assert len(vec)==64
                            record[l][phase]=angle(pos['key'],vec)
                            if phase=='pre':assert vec==native['vectors'][l][phase][j-1]
                        if l=='2':assert distance(pos['pre'][j-1],pos['post'][j-1])<=1e-4
                    table[entry]=record
                else:assert q==s
            for l in ('2','4'):
                pos=r['vectors'][l];k=pos['key'];q=pos['atWrite'];assert q==native['vectors'][l]['atWrite']
                gaps.append(distance(k,entries.setdefault((tuple(s),l),k)))
                if m!='native':gaps.append(distance(k,q if m=='tied' else [q[x] for x in perm]))
                if m=='shuffle':assert distance(k,[traces['tied']['rows'][i]['vectors'][l]['key'][x] for x in perm])<=1e-4
            if i%8==7:
                assert max(errors)==d['errors'][i//8] and max(gaps)==d['gaps'][i//8];errors=[];gaps=[]
        assert len(table)==128
        tables[m]=table;summary[m]=dict(original=d['shared'],writer=d['writer'],relative=d['relative'],
               old=dict(n=1024,before=n0,after=n1,lost=lost,fixed=fixed),maxError=max(d['errors']),maxGap=max(d['gaps']))
    return tables,summary


def recount(rows):
    def joint(value):return sum(r[value][0]==r['receipt'] and r[value][1]!=r['receipt'] for r in rows)
    rcount,ucount=[sum(x['answers'][j]==x['receipt'] for x in rows) for j in (0,1)]
    obj=dict(n=len(rows),joint=joint('answers'),wrong=joint('wrong'),related=rcount,repeat=ucount,
             contrast=rcount-ucount,distinct=sum(len(set(x['answers']))==2 for x in rows),
             favorable=sum(x['delta']>1.e-4 for x in rows),delta=median(x['delta'] for x in rows),
             gainR=median(x['changes'][0] for x in rows),gainU=median(x['changes'][1] for x in rows))
    for l in ('2','4'):
        pre={};post=[]
        for x in rows:
            a,b=x['angles'][l]['post'];post.append(a-b)
            pre.setdefault(tuple(x['query']),x['angles'][l]['pre'])
        r,u=zip(*pre.values());diff=[a-b for a,b in pre.values()]
        obj[l]=dict(n=len(pre),positive=sum(v>1e-4 for v in diff),gap=median(diff),postGap=median(post),r=median(r),u=median(u))
    return obj


def rebuild(stem,cue,data):
    answers,summary=data[cue];wrong=data[69-cue][0]
    offset=0 if stem.startswith('282') else 2
    for m,table in answers.items():
        rows=[]
        for xy,y,role in sorted(table):
            if role:continue
            a,b=[table[xy,y,i] for i in (0,1)];assert a['before']==b['before']
            entry=dict(query=[*xy,cue],receipt=y,held=(xy[1]-xy[0])%4!=offset,
                       supports=[a['source'],b['source']],frozen=a['before'],answers=[a['after'],b['after']],
                       wrong=[wrong[m][xy,y,i]['after'] for i in (1,0)],changes=[a['gain'],b['gain']],delta=a['gain']-b['gain'],
                       angles={l:{p:[a[l][p],b[l][p]] for p in ('pre','post')} for l in ('2','4')})
            rows.append(entry)
        summary[m].update(cases=rows,held=recount([r for r in rows if r['held']]),trained=recount([r for r in rows if not r['held']]))
    a,b,c=[summary[k]['held'] for k in MODES]
    gates={l:b[l]['positive']>=9 and b[l]['gap']>=max(.001,.0005+max(a[l]['gap'],c[l]['gap'])) for l in ('2','4')}
    gates.update(margin=b['favorable']>=32 and b['delta']>=max(.01,max(a['delta'],c['delta'])+.005),
                 answers=b['joint']>=max(24,max(a['joint'],c['joint'])+5) and b['contrast']>=15,
                 retain=summary['tied']['old']['lost']-summary['native']['old']['lost']<=10)
    return dict(arms=summary,gates=gates)


def verify(root,score):
    out={};decisions={}
    for m in ('full','exclude'):
        checks=[]
        for seed in ('282000','283000'):
            stem=seed+'-'+m;data={c:examine(root,stem,c) for c in (34,35)}
            for c in data:
                k=f'{stem}-c{c}';out[k]=rebuild(stem,c,data);checks.append(out[k]['gates'])
        good=set.intersection(*({k for k,v in d.items() if v} for d in checks))
        layers=sorted(good&{'2','4'});decisions[m]=dict(stable=layers,passed=len(layers)>0 and {'margin','answers','retain'}<=good)
    equal(dict(conditions=out,decision=decisions),score)


def audit(root):
    for name,expected in load(STORE/'sources.json').items():
        p=HERE.parents[1]/name
        if name.startswith('core/') and not p.is_file():p=HERE.parents[1]/'github_core'/name
        b=p.read_bytes() if p.suffix=='.gz' else p.read_bytes().replace(b'\r\n',b'\n')
        assert sha256(b).hexdigest()==expected,name
    records=load(STORE/'records.json');assert len(records)==24
    for name,digest in records.items():assert sha256((root/name/'trace.json.gz').read_bytes()).hexdigest()==digest,name
    score=load(STORE/'score.json');verify(root,score)
    print('Checked 24 traces, 1536 writes and 29184 post-write scores.',score['decision'])


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path,nargs='?',default=STORE)
    audit(p.parse_args().root)
