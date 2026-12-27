"""Independent replay from raw T1255 and T1263 model measurements."""
from pathlib import Path
from itertools import product
from collections import Counter,defaultdict
import sys
import gzip
import json
import hashlib

BASE=Path(__file__).resolve().parent


def load(p):
    raw=p.read_bytes()
    return json.loads(gzip.decompress(raw) if p.suffix=='.gz' else raw)


def raw(where,name):
    folder=BASE.parent/where/'results'
    assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==load(folder/'records.json')[name]
    return load(folder/name)


def resolve(values):
    absent={0,1,2,3}.difference(values)
    if len(values)==3 and len(absent)==1:
        return absent.pop()


def replay(doc,index):
    questions=[tuple(q) for q in doc['questions'][:8]]
    bank=[None]*6
    for event in doc['rows'][index]['steps']:
        bank[event['item']]=event['receipt']
        read=event['read']
        assert event['end']==read['state']
        items=[]
        pred=[None]*6
        for i,x in enumerate(questions[2:]):
            u,v=read['coverage'][i+2]
            if (u+v)/2>.99:
                rank=list(map(sum,zip(*read['score'][i+2],strict=True)))
                pred[i]=rank.index(max(rank))
                items.append((x,pred[i]))
        tasks=[]
        for offset in (0,3):
            labels=bank[offset:offset+3]
            answer=resolve(labels)
            kind='early' if None in labels else 'conflict' if answer is None else 'complete'
            tasks.append((questions[offset//3],answer,kind,resolve(pred[offset:offset+3])))
        yield items,tasks


def generate(q,pool,reverse=False):
    encoded=[]
    for item,v in pool:
        eq=[int(i==j) for i,j in zip(q,item,strict=True)]
        if reverse:
            eq[0],eq[1]=eq[1],eq[0]
        index=int(''.join(map(str,eq)),2)
        assert index!=7
        encoded.append((1<<index,v))
    def by_mask(mask):
        return resolve([v for bit,v in encoded if bit & mask])
    return by_mask


def check(loss,record):
    assert loss==record['loss'] and min(loss)==record['minimum']
    winners=[k for k in range(256) if loss[k]==min(loss)]
    known=255
    for w in winners:
        known &= ~(winners[0]^w)
    assert record['winners']==winners
    assert record['unknown']==[i for i in range(8) if not known&1<<i]


def audit_fit(fit):
    docs=[raw('cross_1255',f'282000-c34-{k}.json.gz') for k in ('ab','ba')]
    loss=[[[0]*256 for c in (34,35)] for k in range(3)]
    assert set(fit['curve'])=={'0','1','2','4','8','16','24'}
    for side in (0,1):
        check(loss[0][side],fit['curve']['0'][str(side+34)])
    for n in range(24):
        streams=[replay(d,j) for d,j in zip(docs,(n,(n+7)%24),strict=True)]
        for pair in zip(*streams,strict=True):
            both=pair[0][0]+pair[1][0]
            for own,queries in pair:
                for side,(q,gold,_,_) in enumerate(queries):
                    for branch,fn in enumerate([generate(q,both),generate(q,own),generate(q,both,True)]):
                        for k in range(256):
                            loss[branch][side][k]+=fn(k)!=gold
        if n+1 in (1,2,4,8,16,24):
            for side in (0,1):
                check(loss[0][side],fit['curve'][str(n+1)][str(side+34)])
    for side in (0,1):
        check(loss[1][side],fit['single'][str(side+34)])
        check(loss[2][side],fit['swapped'][str(side+34)])
    check([a+b for a,b in zip(*loss[0],strict=True)],fit['shared'])


def agree(fn,record):
    choices=[fn(mask) for mask in record['winners']]
    if choices.count(choices[0])==len(choices):
        return choices[0]


def audit(folder):
    fit=load(folder/'fit.json')
    audit_fit(fit)
    rows=load(folder/'decisions.json.gz')
    scored=load(folder/'score.json')
    by=defaultdict(lambda:defaultdict(Counter))
    seen=set()
    used=set()
    for seed,first in product(('282000','283000'),('34','35')):
        docs=[raw('fresh_1263',f'{seed}-c{first}-b{b}.json.gz')['branches']['early'] for b in range(3)]
        for j in range(8):
            for t,group in enumerate(zip(*(replay(d,j) for d in docs),strict=True),1):
                pool=[p for items,task in group for p in items]
                for b,(own,questions) in enumerate(group):
                    for side,(q,gold,kind,ref) in enumerate(questions):
                        key=f'{seed}-{first}-{8*b+j:02}-{t}-{side}'
                        assert key not in seen
                        seen.add(key)
                        c=str(q[2])
                        main=fit['curve']['24'][c]
                        f=generate(q,pool)
                        g=generate(q,pool,True)
                        pred={f'n{n}':agree(f,record[c]) for n,record in fit['curve'].items()}
                        pred.update(main=agree(f,main),reference=ref,
                            one=agree(generate(q,own),main),
                            pair=agree(generate(q,group[(b+1)%3][0]+own),main),
                            reverse=agree(generate(q,pool[::-1]),main),
                            frozen=agree(g,main),refit=agree(g,fit['swapped'][c]),
                            cue=resolve([y for x,y in pool if x[2]==q[2]]),
                            two=resolve([y for x,y in pool if sum(a!=b for a,b in zip(x,q))<=1]),
                            shared=agree(f,fit['shared']),single=agree(f,fit['single'][c]),abstain=None)
                        assert rows[key]==dict(query=list(q),answers=pred,gold=gold,kind=kind),key
                        ok=pred['main']==gold
                        if gold is not None and pred['main'] is not None:
                            used.add(c)
                        for k in ['all',seed,'cue'+c,'first'+first,'block'+str(b),kind]:
                            for name,a in pred.items():
                                v=by[k][name]
                                v['n']+=1
                                v['right']+=a==gold
                                v['different']+=a!=pred['main']
                                v['fixed']+=ok and a!=gold
                                v['lost']+=not ok and a==gold
                                v['answered']+=a is not None
                                v['miss']+=a is None and a!=gold
                                v['wrong']+=a is not None and a!=gold
    assert seen==set(rows) and len(seen)==1728 and by==scored['groups']
    consistent=not any(by['all'][k]['different'] for k in ['reference','one','pair','reverse','refit'])
    better=all(min(by[s]['main']['right']-by[s][k]['right']
                   for k in ['cue','two','shared','single','abstain'])>0 for s in ('282000','283000'))
    use=used=={'34','35'}
    assert scored==dict(groups=by,consistent=consistent,better=better,use=use,keep=consistent and better and use)
    print('Verified loss tables, raw histories, decisions and criteria.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else BASE/'results')
