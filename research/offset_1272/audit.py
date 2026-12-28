"""Scalar verification of the stream, independent labels, selection, answers and totals."""
from pathlib import Path
from collections import Counter,defaultdict
from itertools import permutations,product
from math import log1p,exp,fsum
import sys
import gzip
import json
import hashlib

HERE=Path(__file__).resolve().parent


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())


def infer(q,bag,w,coef,support):
    alpha,beta=[log1p(exp(v)) for v in w[16:18]]
    counts=[[0]*4 for _ in range(4)]
    chosen=[]
    unknown=0
    for i,(x,v,pair) in bag.items():
        index=int(str(q[-1]-34)+''.join(str(int(a==b)) for a,b in zip(q,x,strict=True)),2)
        observed=support[index]>0
        unknown+=int(not observed)
        if 1/(1+exp(-w[index]))<=.5:
            continue
        chosen.append(i)
        scores=[alpha*a+beta*b for a,b in zip(*pair,strict=True)]
        top=scores.index(max(scores))
        counts[0][top]+=1
        counts[2][v]+=1
        if observed:
            counts[1][top]+=1
            counts[3][v]+=1

    def choice(tally):
        z=fsum([coef[0],coef[1]*sum(tally),coef[2]*sum(t**2 for t in tally)])
        if z>0:
            return max(range(4),key=lambda j:w[19]*tally[j]+w[20]*tally[j]**2)
    return sorted(chosen),unknown,list(map(choice,counts))


def audit(root,source=None):
    source=source or root
    fit,head=[read(HERE.parent/folder/'results/fit.json') for folder in ('reader_1269','split_1271')]
    records=read(root/'decisions.json.gz')
    summary=read(root/'score.json')
    assert len(records)==1152
    groups=defaultdict(Counter)
    first={}
    peak=Counter()
    all_values=list(permutations(range(4),3))
    for seed,layout in product([282000,283000],[34,35]):
        doc=read(source/f'{seed}-c{layout}.json.gz')
        q=doc['questions']
        assert len(q)==len(set(map(tuple,q)))==40
        assert q[24:]==[[a,b,32] for a,b in product(range(16,20),range(24,28))]
        assert (doc['historyBytes'],doc['personalBytes'])==(108,131072)
        for g in range(6):
            e,s=divmod(g,2)
            a,b,c=q[g]
            assert [a,b,c]==[16+e,24+e+(layout-34)*s,34+s]
            for p in range(3):
                x,y,z=q[6+3*g+p]
                assert z==c
                if s:
                    assert x==a and (y-b)%4==[1,3,2][p]
                else:
                    assert y==b and (x-a)%4==[2,3,1][p]
        for j,ep in enumerate(doc['rows']):
            bank={}
            before=None
            for t,entry in enumerate(ep['steps'],1):
                prefix=f'{seed}-{layout}-{j}'
                key=prefix+f'-{t:02}'
                r=records[key]
                g=(j-t+1)%6
                p=(g+j+min(3,(t-1)//6))%3
                i=g*3+p
                triple=all_values[(30*j+5*g+7)%24]
                y=triple[(p+(25<=t<=30))%3]
                assert entry['item']==r['slot']==i and entry['receipt']==y
                if i in bank:
                    assert (bank[i]==y)==(19<=t<=24)
                bank[i]=y
                assert r['labels']==[bank.get(n) for n in range(18)]
                obs=entry['read']
                assert r['state']==entry['end']==obs['state']
                assert entry['constraint']==r['constraint']
                active=[(a+b)/2>.99 for a,b in obs['coverage']]
                expected=[k-6 in bank for k in range(40)]
                assert active==r['opened']
                assert [a and b for a,b in zip(active,expected,strict=True)]==r['active']
                v=Counter(steps=1,read=len(bank))
                v['falseOpen']=sum(a and not b for a,b in zip(active,expected,strict=True))
                v['channel']=sum(b and not a for a,b in zip(active,expected,strict=True))
                for c in entry['constraint'].values():
                    v['rank']+=int(c['rank']!=len(bank))
                    v['residual']+=int(c['current']>1e-6 or c['spill']>1e-6)
                    v['norm']+=int(c['relative']>1)
                    for field in ('current','spill','relative'):
                        peak[field]=max(peak[field],c[field])
                old=[a.index(max(a)) for a in obs['rank'][24:]]
                assert old==r['old']
                v['old']=sum(x!=n%4 for n,x in enumerate(old))
                bag={k:(q[k+6],value,obs['score'][k+6]) for k,value in bank.items() if active[k+6]}
                for k in range(18):
                    answer=None
                    if k in bag:
                        u,z=bag[k][2]
                        answer=max(range(4),key=lambda ix:u[ix]+z[ix])
                    assert answer==r['pred'][k]
                    v['item']+=int(answer!=bank.get(k))
                for n,target in enumerate(q[:6]):
                    valid={k for k in bank if q[k+6][-1]==target[-1] and q[k+6][1-n%2]==target[1-n%2]}
                    missing=set(range(4))-{bank[k] for k in valid}
                    kind='incomplete' if len(valid)<3 else 'conflict' if len(missing)>1 else 'complete'
                    gold=missing.pop() if kind=='complete' else None
                    assert gold==r['gold'][n]
                    v[kind]+=1
                    for name in ['1','2']:
                        params=fit['models']['joint'+name]['weights']
                        coef=head['hard'+name]['full']['coef']
                        chosen,unseen,choices=infer(target,bag,params,coef,fit['counts'])
                        data=r[name]
                        assert data['selected'][n]==chosen and data['novel'][n]==unseen
                        valid_on=valid.intersection(bag)
                        v[name+'extra']+=sum(a not in valid_on for a in chosen)
                        v[name+'skipped']+=sum(a not in chosen for a in valid_on)
                        v[name+'novel']+=int(unseen!=0)
                        for mode,a in zip(['main','observed','table','both'],choices,strict=True):
                            assert data[mode][n]==a
                            v[name+mode]+=int(a!=gold)
                        if choices[0]!=gold:
                            v[name+('miss' if choices[0] is None else kind+'Wrong')]+=1
                            v[name+'withNovel']+=int(unseen!=0)
                if t==18:
                    before=r
                if t in (24,36):
                    v['sameState']=int(before['state']==r['state'])
                    v['returnChecks']=1
                    def combine(row):
                        return row['old']+row['pred']+row['1']['main']+row['2']['main']
                    v['changed']=sum(a!=b for a,b in zip(combine(before),combine(r),strict=True))
                bad=sum(v[k] for k in ['rank','residual','norm','old','item','channel','changed']+
                        [m+c for m in ('1','2') for c in ('main','extra','skipped')])
                if bad:
                    first.setdefault(prefix,key)
                v['badSteps']=int(bad>0)
                phase=['teach','teach','teach','repeat','conflictPhase','restore'][(t-1)//6]
                for tag in ['all',str(seed),str(layout),f'{seed}-{layout}',phase]:
                    groups[tag].update(v)
    assert groups['all']['steps']==1152
    assert summary['groups']==groups and summary['peaks']==peak
    assert summary['first']==first and summary['keep']==(len(first)==0)
    print('Checked all observed scores, selection, diagnoses and return comparisons.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(*(map(Path,sys.argv[1:]) if len(sys.argv)>1 else [HERE/'results']))
