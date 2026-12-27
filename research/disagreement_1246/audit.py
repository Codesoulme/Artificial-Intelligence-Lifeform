"""Recover active input histories and disagreement tables independently."""
from pathlib import Path
from collections import defaultdict
import gzip,json,sys
HERE=Path(__file__).resolve().parent


def load(p):return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())


def audit(out):
    rows=load(out/'decisions.json.gz');doc=load(out/'score.json'); tables=defaultdict(list); seen=set()
    for folder,stages,batch in [('amend_1242',{'before':'before','after':'ordinary'},'A'),
                                ('erase_1244',{'after':'projected'},'A'),
                                ('novel_1245',{'before':'before','baseline':'ordinary','after':'projected'},'B')]:
        for file in (HERE.parent/folder/'results').glob('28*-c*.json.gz'):
            data=load(file)
            for n,r in enumerate(data['rows']):
                ep=f"{batch}-{data['seed']}-{data['first']}-{n:02}"
                for key,stage in stages.items():
                    count=6 if key=='before' else 7
                    for i in range(6):
                        name=f'{ep}-{stage}-{i}';assert name not in seen;seen.add(name)
                        lag,e=next((d,e) for d,e in enumerate(reversed(r['steps'][:count])) if e['item']==i)
                        a,b=r[key]['score'][i+2];values=(a,b,list(map(sum,zip(a,b))))
                        pred=[max(range(4),key=x.__getitem__) for x in values]
                        tie=any(sorted(x)[-1]==sorted(x)[-2] for x in values)
                        slot=r['steps'][-1]['item']==i
                        assert rows[name]==dict(answers=pred,gold=e['receipt'],lag=lag,changed=slot,tie=tie,state=r[key]['state'])
                        for tag in [stage,f'{stage}-{batch}',f'{stage}-lag{lag}',stage+('-slot' if slot else '-other')]:
                            tables[tag].append((ep,pred[0]!=pred[1],*[y!=e['receipt'] for y in pred],tie))
    assert len(seen)==3456 and seen==set(rows) and set(tables)==set(doc['cells'])
    passed={}
    for g,v in tables.items():
        eps,flag,x,y,bad,tie=map(list,zip(*v)); warned={i for i,a in enumerate(flag) if a}; err={i for i,a in enumerate(bad) if a}
        assert doc['cells'][g]==dict(count=len(v),layer2=sum(x),layer4=sum(y),mean=len(err),warn=len(warned),
            caught=len(warned&err),missed=len(err-warned),false=len(warned-err),ties=sum(tie),
            episodes=len(set(eps)),affected=len({eps[i] for i in warned}))
        if g in ('before-A','before-B'):passed[g]=err<=warned and len(warned-err)<=(len(v)-len(err))//100
    assert doc['checks']==passed and doc['passed']==all(passed.values())
    print('Verified 3456 recalls and every warning and missed error')


if __name__=='__main__':audit(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'results')
