"""Independent tally from receipts and paired final-step layer cosines."""
from pathlib import Path
from collections import Counter,defaultdict
import json,sys,gzip
HERE=Path(__file__).resolve().parent


def pick(v):return max(range(4),key=v.__getitem__)


def audit(root,path):
    report=json.loads(path.read_bytes());assert set(report['seeds'])=={'282000','283000'}
    arms=set(report['overall']);assert len(arms)==8
    counts=defaultdict(Counter);pos=defaultdict(Counter);steps=episodes=0
    for seed,doc in report['seeds'].items():
        index={(r['first'],r['mode'],r['number']):r for r in doc['rows']}
        assert len(index)==144
        for f in root.glob(seed+'-c*-p*/trace.json.gz'):
            new=json.loads(gzip.decompress(f.read_bytes()))
            prev=HERE.parent/'variation_1231/results'/f.relative_to(root)
            old=json.loads(gzip.decompress(prev.read_bytes()))
            for b,p in zip(new['batches'],old['batches'],strict=True):
                for n,(row,r) in enumerate(zip(b['rows'],p['rows'],strict=True)):
                    assert row['steps']==r['steps'] and row['initial']==r['initial']
                    steps+=6
                    if new['part']==-1:continue
                    v=index[new['cue'],b['mode'],new['part']+n];episodes+=1
                    y={s['item']+2:s['receipt'] for s in r['steps']}
                    final=r['steps'][-1];assert final['updated']==v['state']
                    for j in range(24):
                        use=sum(final['coverage'][j])>1.98 and sum(final['fraction'][j])>.25
                        assert use==v['active'][j]
                        z=row['scores32'];base=pick(final['rank'][j]);choices={'original':base,'native':pick(final['after'][j])}
                        for method in ('direct','full','whiten'):
                            choices[method]=max(range(4),key=lambda i:sum(layer[i] for layer in z[method][j]))
                        choices['shifted']=max(range(4),key=lambda i:sum(layer[(i-1)%4] for layer in z['direct'][j]))
                        choices['layer2'],choices['layer4']=map(pick,z['direct'][j]);assert arms==choices.keys()
                        for k,a in choices.items():
                            chosen=a if use else base
                            assert chosen==v['choices'][k][j]
                            c=counts[k]
                            if j in y:
                                ok=chosen==y[j];correct=base==y[j]
                                c['right']+=ok;c['priorWrong']+=not correct
                                c['rescued']+=ok and not correct;c['added']+=correct and not ok
                                pos[k][seed,new['cue'],b['mode'],j]+=ok
                            else:c['oldChanged' if j>=8 else 'unseenChanged']+=chosen!=base
    assert episodes==288 and steps==report['steps']==1920
    for k,c in counts.items():
        assert len(pos[k])==64
        c['worst']=min(pos[k].values())
        assert all(c[f]==val for f,val in report['overall'][k].items() if f!='checks')
        for (seed,cue,mode,j),hits in pos[k].items():
            idx=([2,3,5,6] if mode=='replay' else list(range(2,8))).index(j)
            assert report['seeds'][seed]['groups'][f'{cue}-{mode}'][k]['recall'][idx]==hits
    m=counts['direct']
    assert report['passed']==(m['rescued']>=18 and m['added']<=3 and m['worst']>=22 and
           m['right']>=768+counts['shifted']['right'] and m['oldChanged']==m['unseenChanged']==0)
    print('Audited 288 episodes, 64 positions, eight readouts')


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    if len(sys.argv)==1:audit(HERE/'results',HERE/'results/score.json')
    else:audit(*map(Path,sys.argv[1:]))
