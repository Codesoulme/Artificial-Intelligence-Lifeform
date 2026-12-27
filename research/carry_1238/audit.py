"""Audit T1238 independently from receipt identities, class energies and question order."""
from collections import Counter,defaultdict
from pathlib import Path
import json,gzip,math,sys
HERE=Path(__file__).resolve().parent


def read(p):return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())


def audit(root,file):
    doc=read(file);counts=defaultdict(Counter);goldset={};pred={};steps=0
    for seed,d in doc['seeds'].items():
        index={(v['first'],v['mode'],v['number']):v for v in d['rows']};assert len(index)==144
        for path in root.glob(seed+'-*/trace.json.gz'):
            new=read(path);old=read(HERE.parent/'mixed_1234/results'/path.relative_to(root))
            cue=old['cue']
            for a,b in zip(new['batches'],old['batches'],strict=True):
                for n,(z,r) in enumerate(zip(a['rows'],b['rows'],strict=True)):
                    seq=r['steps'];steps+=len(seq)
                    assert z['states']==[r['initial']]+[s['updated'] for s in seq]
                    if old['part']<0:continue
                    mode=b['mode'];number=old['part']+n;v=index[cue,mode,number]
                    y={s['item']+2:s['receipt'] for s in seq};last=seq[-1]
                    assert v['state']==last['updated'] and len(y)==6
                    for k,values in z['values'].items():
                        c=counts[seed,k,f'{cue}-{mode}'];joint=True
                        for j,e in enumerate(values):
                            on=sum(last['coverage'][j])>1.98 and sum(last['fraction'][j])>.25
                            scope=sum(last['fraction'][j])>.25
                            assert on==(j in y)
                            if on:
                                w=r['scores32']['whiten'][j];choice=max(range(4),key=lambda i:w[0][i]+w[1][i])
                            elif scope:
                                assert sum(e)>0
                                choice=min(range(4),key=e.__getitem__)
                            else:
                                choice=max(range(4),key=last['before'][j].__getitem__)
                            low,second,*_=sorted(e);issue=on or not scope or 8*(second-low)>=sum(e)
                            answer=choice if issue else None
                            if j>=2:
                                assert answer==v['arms'][k]['protected'][j-2]
                                if on:c['taught']+=answer==y[j]
                                else:c['old']+=answer==old['tests'][j][1]-24
                                continue
                            assert scope and not on
                            z0=v['arms'][k]['targets'][j];assert z0['answer']==answer and z0['raw']==choice
                            assert abs(z0['gap']-(second-low)/sum(e))<1e-10
                            p=[1/sum(math.exp(4*(s-x)/sum(e)) for x in e) for s in e] if issue else [.25]*4
                            assert max(abs(x-y0) for x,y0 in zip(z0['p'],p,strict=True))<1e-10
                            seen=set(y[2+3*j+i] for i in range(3));assert (len(seen)==3)==(mode[j]=='U')
                            pred[seed,k,number,j,mode,cue]=choice,issue
                            if len(seen)==3:
                                gold,=set(range(4))-seen;assert v['truth'][j]==gold
                                goldset[seed,number,j,mode,cue]=gold
                                c['raw']+=choice==gold;c['held']+=not issue;c['n']+=1;c['right']+=answer==gold
                                joint &= answer==gold
                            else:
                                assert v['truth'][j] is None
                                c['issued']+=issue;c['ambiguous']+=1
                                c['loss']+=sum(sum((x-(i==g))**2 for i,x in enumerate(p)) for g in range(4))/4
                        c['joint']+=joint
    assert len(counts)==48 and len(pred)==2304 and steps==doc['steps']==1920
    pairs=defaultdict(Counter)
    for (seed,k,n,j,m,first),x in pred.items():
        if m=='UU':
            changed='DU' if j else 'UD'
            p=pred[seed,k,n,j,changed,first]
            pairs[seed,k,'other'][x,p]+=1
        if first==34+j:
            p=pred[seed,k,n,j,m,69-first]
            pairs[seed,k,'order'+m[j]][x,p]+=1
    assert len(pairs)==24
    for (seed,k,name),counter in pairs.items():
        c=Counter()
        for ((a,x),(b,y)),n in counter.items():
            c['n']+=n;c['flip']+=n*(x!=y);c['rise']+=n*(y>x);c['drop']+=n*(x>y);c['raw']+=n*(a!=b)
        assert dict(c)==doc['seeds'][seed]['pairs'][k][name]
    for (seed,k,name),c in counts.items():
        ref=doc['seeds'][seed]['cells'][k][name]
        for field,value in ref.items():
            if field=='brier':
                if c['ambiguous']:assert abs(value-c['loss']/c['ambiguous'])<1e-10
                else:assert value is None
            else:assert c[field]==value
    for k,total in doc['overall'].items():
        groups=[c for (_,a,_),c in counts.items() if a==k]
        for f in ('joint','held','right','n','raw','issued','ambiguous','taught','old'):
            assert sum(c[f] for c in groups)==total[f]
        for name,obj in total['pairs'].items():
            for f,v in obj.items():assert v==sum(d['pairs'][k][name][f] for d in doc['seeds'].values())
        checks=dict(other=total['pairs']['other']['flip']<=10,order=total['pairs']['orderU']['flip']<=27,
            seeds=all(d['pairs'][k][n]['flip']<=d['pairs']['base'][n]['flip'] for d in doc['seeds'].values() for n in ('other','orderU')),
            raw=total['raw']>=380,protected=total['old']==4608 and total['taught']==1728,
            risk=all(c['issued']<2 and c['loss']<=.76*c['ambiguous'] for c in groups),
            answer=all(c['joint']>=22 for c in groups))
        assert checks==total['checks'] and total['worst']==min(c['joint'] for c in groups)
        assert total['maxIssued']==max(c['issued'] for c in groups)
        assert abs(total['worstBrier']-max(c['loss']/c['ambiguous'] for c in groups if c['ambiguous']))<1e-10
    assert doc['passed']==(doc['direction'] and all(doc['overall']['tail']['checks'].values()))
    transitions=defaultdict(Counter)
    for (seed,k,n,j,m,first),(a,x) in pred.items():
        if k in ('base','metric') and m[j]=='U':
            b,y=pred[seed,('tail' if k=='base' else 'tailMetric'),n,j,m,first]
            c=transitions[seed,k,'early' if first==34+j else 'late']
            c['drop']+=x and not y;c['rise']+=y and not x;c['flip']+=x!=y;c['raw']+=a!=b
            gold=goldset[seed,n,j,m,first]
            c['prior']+=x and a==gold;c['final']+=y and b==gold
            c['before']+=not x;c['after']+=not y
    assert len(transitions)==8
    for (seed,k,name),c in transitions.items():assert dict(c)==doc['seeds'][seed]['effect'][k][name]
    byseed=[sum(transitions[s,'base',p]['flip'] for p in ('early','late')) for s in doc['seeds']]
    assert doc['material']==(sum(byseed)/384>=.05 and all(byseed))
    assert doc['direction']==all(c['final']-c['prior']>=int(p=='late') for (s,k,p),c in transitions.items() if k=='base')
    print('Audited 1,920 steps, 2,304 target decisions and all paired flip counts')


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    if len(sys.argv)==1:audit(HERE/'results',HERE/'results/score.json')
    else:audit(*map(Path,sys.argv[1:]))
