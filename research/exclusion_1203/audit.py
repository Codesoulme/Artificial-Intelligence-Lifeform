"""Independent recount from the archived sequences. Requires only Python 3.11+."""
from collections import Counter,defaultdict
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
STORE=HERE/'results'


def load(path):
    raw=path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix=='.gz' else raw)


def top(z):
    assert len(z)==4 and all(math.isfinite(v) for v in z)
    return max(range(4),key=z.__getitem__)


def check_base(root,seed):
    d=load(root/f'{seed}-base/check.json');initial=load(root/f'{seed}-base/train.json')
    assert initial['finish'][0]==d['initial'] and len(initial['warm'])==16
    assert d['sameExclusion'] and d['same'] and d['unchanged'] and d['old']>=15
    assert len(d['derivatives'])==12 and max(d['derivatives'])<=1e-7
    r=d['byLabel'];assert len(r)==3 and len({item['loss']['exclude'] for item in r})==1
    assert {v['z'] for v in r}==set(range(4))-{d['first'][1][2]} and r[0]['z']==d['first'][1][3]
    assert d['passed']==(r[0]['diff']>1e-4 and r[1]['shift']>1e-4)
    effect=math.sqrt(sum((v['norm']*v['diff'])**2 for v in r)/sum(v['norm']**2 for v in r))
    assert abs(effect-d['diff'])<1e-12 and d['shift']==min(v['shift'] for v in r[1:])
    assert min(d['shift'],effect)>1e-4 and d['amendedPass']
    return initial,d


def history(root,seed,m,meta):
    base,check=check_base(root,seed)
    prev=base['finish'];rows=[];per=defaultdict(list);pos=Counter();neg=Counter();training=set();gap=0
    for n in (24,48,72,96):
        segment=load(root/f'{seed}-{m}-s{n}/train.json')
        assert segment['begin']==prev and segment['sources']==base['sources']
        prev=segment['finish'];counts=[0,0,0];total=0
        for r in segment['records']:
            assert r['step']==len(rows)+1
            a,b,o=r['rows'];rows.append(r['rows']);assert a[1:3]==b[1:3]
            assert o[2:]==[o[0][1]-24,o[1][1]-24] and o[0][2]==o[1][2]==32
            for row,hist in ((a,pos),(b,neg)):
                s,q,y,z=row;axis=q[2]-34;assert axis in (0,1) and s[2]==q[2]
                assert (q[1]-q[0])%4==(0 if seed==282000 else 2)
                assert (s[axis]==q[axis])==(y==z)==(row is a)
                assert sorted(abs(j-k) for j,k in zip(s,q))==[0,0,1]
                hist[tuple(s),y]+=1;training.add((tuple(s),tuple(q)))
            per[tuple(b[0]),tuple(b[1]),b[2]].append(b[3])
            # Reconstruct actual per-step loss in float64 from the score archive.
            loss=0
            for j,(row,z) in enumerate(zip(r['rows'],r['prediction'],strict=True)):
                values=[math.exp(v-max(z)) for v in z];den=sum(values)
                num=sum(t for k,t in enumerate(values) if k!=row[2]) if j==1 and m=='exclude' else values[row[3]]
                loss+=math.log(den/num)/3
                counts[j]+=top(z)!=row[2] if j==1 else top(z)==row[3]
            e=r['detail'];gap=max(gap,abs(e['task']-loss),abs(r['loss']-(loss+.1*e['source']+.15*sum(e['reconstruct']))))
            total+=r['loss']
        item=meta['curve'][n//24-1];assert counts==item['counts'] and total/24==item['meanLoss']
        assert item['old']==sum(top(z)==i%4 for i,z in enumerate(segment['old']))
    assert pos==neg and len(per)==32 and len(rows)==96 and rows[0]==check['first']
    for (s,q,y),zs in per.items():assert sorted(zs)==sorted(set(range(4))-{y})
    assert gap<1e-4 and prev[0]==meta['shared']
    pre,post=([top(z)==i%4 for i,z in enumerate(b['old'])] for b in (base,segment))
    assert len(pre)==len(post)==16 and sum(pre)==meta['before']==check['old'] and sum(post)==meta['after']
    assert sum(a and not b for a,b in zip(pre,post))==meta['offlineDamage']
    return rows,training,gap


def table(root,seed,m,cue,training,shared):
    trace=load(root/f'{seed}-{m}-c{cue}/trace.json.gz')
    assert (trace['seed'],trace['method'],trace['cue'],trace['shared'])==(seed,m,cue,shared)
    entries={};damage=0;baseline={};changes=0
    for batch in trace['batches']:
        assert len(batch['rows'])==8 and batch['diff']<=1e-4
        for r in batch['rows']:
            s=tuple(r['question']);y=r['receipt'];assert s[2]==cue and r['initial']!=r['updated']
            assert r['queries'][0]==list(s) and len(r['queries'])==19
            for i,(v,pre,post) in enumerate(zip(r['queries'],r['frozen'],r['after'],strict=True)):
                q=tuple(v);orig=baseline.setdefault(q,pre)
                assert max(abs(a-b) for a,b in zip(orig,pre))<=1e-4 and top(orig)==top(pre)
                if i>=3:
                    assert q==(16+(i-3)//4,24+(i-3)%4,32)
                    damage+=top(pre)==(i-3)%4 and top(post)!=(i-3)%4
                else:
                    if i:assert (s,q) not in training and sorted(abs(a-b) for a,b in zip(s,q))==[0,0,2]
                    assert (s,q,y) not in entries
                    entries[s,q,y]=top(pre),top(post);changes+=top(pre)!=top(post)
    assert len(entries)==192
    return entries,damage,changes


def recount(cue,tables,trained):
    totals={k:Counter() for k in ('active','frozen','mismatch')}
    groups={k:Counter() for k in ('held','trained')};items=[];passed=set()
    for i in range(16):
        x=16+i//4;z=24+i%4
        a,b=(x,z^2),(x^2,z)
        if cue==35:a,b=b,a
        q=(x,z,cue);held=q not in trained
        def lookup(c,v,write):return [tables[c][s+(c,),(x,z,c),v][write] for s in ((x,z),a,b)]
        for y in range(4):
            for mode,t in totals.items():
                for v in range(4):
                    if (mode=='mismatch')==(y==v):continue
                    same,u,w=lookup(cue,v,int(mode!='frozen'))
                    t.update(n=1,same=int(same==y),related=int(u==y),repeat=int(w==y),varies=int(u!=w),joint=int(u==y and w!=y))
            same,u,w=lookup(cue,y,1);f,fp,fn=lookup(cue,y,0);_,wp,wn=lookup(69-cue,y,1)
            joint=u==y and w!=y
            if held and joint:passed.add((q,y))
            groups['held' if held else 'trained'].update(n=1,joint=int(joint),wrong=int(wp==y and wn!=y),
                frozen=int(fp==y and fn!=y),related=int(u==y),repeat=int(w==y),varies=int(u!=w))
            items.append(dict(query=list(q),supports=[[*a,cue],[*b,cue]],same=same,receipt=y,related=u,other=w,
                              held=held,wrong=[wp,wn],frozen=f))
    for v in totals.values():v['selectivity']=(v['related']-v['repeat'])/v['n']
    assert groups['held']['n']==48 and groups['trained']['n']==16
    return totals,groups,items,passed


def verify(root,report):
    errors=[]
    assert [r['seed'] for r in report]==[282000,283000]
    for r in report:
        seed=r['seed'];assert r['check']==check_base(root,seed)[1]
        wins={};ref=None
        for m in ('full','exclude'):
            meta=r['training'][m];rows,training,gap=history(root,seed,m,meta);errors.append(gap)
            if ref is None:ref=rows
            assert rows==ref
            data={c:table(root,seed,m,c,training,meta['shared']) for c in (34,35)}
            for c,(table_c,damage,changes) in data.items():
                arm=r['results'][str(c)][m]
                metrics,groups,items,wins[m,c]=recount(c,{k:v[0] for k,v in data.items()},{q for s,q in training})
                assert (metrics,groups,items)==(arm['metrics'],arm['groups'],arm['cases'])
                assert (damage,changes,64)==(arm['damage'],arm['answerChanges'],arm['writes'])
                h=groups['held'];a=metrics['active']
                assert arm['gates']==dict(held=h['joint']>=24,wrong=h['joint']>=h['wrong']+5,frozen=h['joint']>=h['frozen']+5,
                    allPairs=a['joint']>=32,related=a['related']>=39,same=a['same']>=39,
                    selective=a['selectivity']>=.30,retained=meta['offlineDamage']==0 and damage<=51)
        for c in (34,35):
            pair=r['results'][str(c)];a,b=wins['full',c],wins['exclude',c]
            assert (len(b-a),len(a-b),len(a&b))==(pair['wins'],pair['losses'],pair['both'])
            assert pair['passed']==(len(b)>=len(a)+5 and all(pair['exclude']['gates'].values()))
    return max(errors)


def audit(root):
    for rel,digest in load(STORE/'sources.json').items():
        p=HERE.parents[1]/rel
        if not p.exists() and rel.startswith('core/'):p=HERE.parents[1]/'github_core'/rel
        assert hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==digest,rel
    for rel,digest in load(STORE/'records.json').items():
        raw=(root/rel).read_bytes()
        if rel.endswith('.json'):raw=raw.replace(b'\r\n',b'\n')
        assert hashlib.sha256(raw).hexdigest()==digest,rel
    results=load(STORE/'score.json');error=verify(root,results)
    for r in results:
        for c,p in r['results'].items():
            print(r['seed'],c,'held /48 full, exclude:',*[p[m]['groups']['held']['joint'] for m in ('full','exclude')], 'pass:',p['passed'])
    print('Verified 384 steps, 512 branches. Maximum absolute loss error:',error)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',type=Path,nargs='?',default=STORE)
    audit(cli.parse_args().root)
