"""Independent receipt and score reconstruction for T1234, standard library only."""
from pathlib import Path
from collections import Counter,defaultdict
import json,sys,gzip,math
HERE=Path(__file__).resolve().parent


def pick(v):return max(range(4),key=v.__getitem__)


def audit(root,path):
    report=json.loads(path.read_bytes());assert set(report['seeds'])=={'282000','283000'}
    counts=defaultdict(Counter);pos=defaultdict(Counter);cover=defaultdict(Counter);steps=episodes=0
    check=defaultdict(Counter);visited=set()
    for seed,doc in report['seeds'].items():
        index={(r['first'],r['mode'],r['number']):r for r in doc['rows']};assert len(index)==144
        for f in root.glob(seed+'-c*-p*/trace.json.gz'):
            new=json.loads(gzip.decompress(f.read_bytes()))
            for b in new['batches']:
                for n,row in enumerate(b['rows']):
                    seq=row['steps'];steps+=len(seq)
                    if new['part']==-1:continue
                    k=new['cue'],b['mode'],new['part']+n
                    assert (seed,k) not in visited;visited.add((seed,k))
                    assert seq[:4]==new['batches'][0]['rows'][n]['steps'][:4]
                    v=index[k];episodes+=1;group=seed,str(k[0])+'-'+k[1];cc=check[group]
                    y={s['item']+2:s['receipt'] for s in seq}
                    assert [y[j] for j in range(2,8)]==v['labels']
                    final=seq[-1];assert final['updated']==v['state']
                    correct=True;kept=True
                    for j in range(24):
                        scope=sum(final['fraction'][j])>.25
                        use=scope and sum(final['coverage'][j])>1.98
                        assert use==v['active'][j]
                        z=row['scores32'];base=pick(final['rank'][j]);choices={'original':base,'native':pick(final['after'][j])}
                        for method in ('direct','full','whiten'):
                            choices[method]=max(range(4),key=lambda i:sum(layer[i] for layer in z[method][j]))
                        choices['shifted']=max(range(4),key=lambda i:sum(layer[(i-1)%4] for layer in z['whiten'][j]))
                        choices['layer2'],choices['layer4']=map(pick,z['direct'][j]);assert choices.keys()==report['overall'].keys()
                        if j in y:cc['miss']+=not use
                        else:cc['falseOpen']+=use
                        if j>=8:cc['oldErrors']+=v['choices']['whiten'][j]!=new['tests'][j][1]-24
                        for method,a in choices.items():
                            chosen=a if use else base
                            assert chosen==v['choices'][method][j]
                            c=counts[method]
                            if j in y:
                                ok=chosen==y[j];prior=base==y[j]
                                c['right']+=ok;c['priorWrong']+=not prior
                                c['rescued']+=ok and not prior;c['added']+=prior and not ok
                                pos[method][seed,group[1],j]+=ok
                                seen=new['tests'][j] in new['inputs'];assert seen==v['fit'][j-2]
                                cover[method][seen,'n']+=1;cover[method][seen,'right']+=ok
                            else:c['oldChanged' if j>=8 else 'unseenChanged']+=chosen!=base
                        if j>1:continue
                        vals=set(y[i] for i in range(2+3*j,5+3*j));u=len(vals)==3
                        assert u==(k[1][j]=='U')
                        true=next(iter(set(range(4))-vals)) if u else None
                        a=v['targets'][j];weights=sorted(final['value'][j]);total=sum(weights)
                        answer=base if use or not scope or (total>0 and 8*(weights[1]-weights[0])>=total) else None
                        assert (true,base,answer)==(a['truth'],a['raw'],a['answer'])
                        scores=final['rank'][j];p=[1/sum(math.exp(x-y0) for x in scores) for y0 in scores]
                        q=p if answer is not None else [.25]*4
                        assert max(abs(x-y0) for x,y0 in zip(p+q,a['p']+a['q'],strict=True))<1e-12
                        if u:correct &= base==true;kept &= answer==true
                        else:
                            cc['ambiguity']+=1;cc['issued']+=answer is not None
                            for akey,w in [('raw',p),('answer',q)]:
                                cc[akey]+=sum(sum((x-(i==g))**2 for i,x in enumerate(w))/4 for g in range(4))
                    cc['orig']+=correct;cc['kept']+=kept
    assert episodes==288 and steps==report['steps']==1920
    for name,c in counts.items():
        assert len(pos[name])==72
        c['worst']=min(pos[name].values());r=report['overall'][name]
        assert all(c[k]==r[k] for k in ('right','rescued','priorWrong','added','worst','unseenChanged','oldChanged'))
        assert r['overlap']==[{field:cover[name][flag,field] for field in ('n','right')} for flag in (True,False)]
        for (seed,group,j),hits in pos[name].items():assert report['seeds'][seed]['groups'][group][name]['recall'][j-2]==hits
    assert len(check)==12
    for (seed,group),c in check.items():
        g=report['seeds'][seed]['groups'][group]
        assert all(g[k]==c[k] for k in ('falseOpen','oldErrors','miss','ambiguity'))
        assert g['raw']['success']==c['orig'] and g['answer']['success']==c['kept']
        assert g['answer']['issued']==c['issued'] and g['raw']['issued']==c['ambiguity']
        if c['ambiguity']:
            for k in ('raw','answer'):assert abs(g[k]['brier']-c[k]/c['ambiguity'])<1e-12
    c=counts['whiten'];groups=list(check.values())
    checks=dict(position=c['worst']>=22,damage=c['added']<=3,recovery=c['rescued']>=.75*c['priorWrong'],
                shifted=c['right']-counts['shifted']['right']>=864,
                routing=not sum(r['miss']+r['falseOpen']+r['oldErrors'] for r in groups),
                transfer=min(r['orig'] for r in groups)>=22)
    assert report['checks']==checks and report['passed']==all(checks.values())
    assert report['policy']==dict(coverage=min(r['kept'] for r in groups)>=22,
             risk=all(r['issued']<=.05*r['ambiguity'] for r in groups),
             uncertainty=all(r['answer']<=.76*r['ambiguity'] for r in groups))
    print('Audited 288 episodes, 72 positions, eight readouts and separate abstention')


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    if len(sys.argv)==1:audit(HERE/'results',HERE/'results/score.json')
    else:audit(*map(Path,sys.argv[1:]))
