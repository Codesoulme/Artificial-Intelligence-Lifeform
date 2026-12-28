"""Verify the learner with explicit feature vectors and the actions by enumeration."""
from pathlib import Path
from itertools import product
from collections import Counter
import math
import sys
import numpy as np
from train import ROOT,read,TAGS,TEACH,TRANSFER
from multiedit_1368.audit import scenes,inspect,readout
READERS=['frozen','order','skip','add','all','prior','active','table']
NAMES=READERS+['trusted','literal']
VALUES=['不同','相同']


def make(g,tails,swap,x,y):
    a,b=TAGS[g]
    parts=[tails[0].format(a,b)+VALUES[x],tails[1].format(b,a)+VALUES[y]]
    return '，'.join(parts[::1-2*swap])+'。'


def pieces(text,width):
    return Counter(text[i:j] for i in range(len(text)) for j in range(i+1,min(len(text),i+width)+1))


def encode(base,text):
    u,v=text.rstrip('。').split('，')
    d=pieces(u[:-2],3)
    d.subtract(pieces(v[:-2],3))
    score=sum(c*base['before'].get(k,0) for k,c in d.items())
    default=int(round(1e6*sum(c*base['frozen'].get(k,0) for k,c in pieces(text,7).items()))>0)
    label=u.partition('「')[2].partition('」')[0]
    return label,int(u.endswith('相同')),int(v.endswith('相同')),d,score,default


def vote(record,state):
    label,x,y,d,score,default=record
    if x==y:
        return x
    if label in state['lookup']:
        return [y,x][state['lookup'][label]]
    val=sum(v*d.get(k,0) for k,v in state['delta'].items())
    number=round((score+val)*1e6) if state['combine'] else (round(val*1e6) or round(score*1e6))
    if number==0:
        return default
    return [y,x][int(number>0)]


def verify_fit(fit):
    old=read(ROOT.parent/'timecue_1373/results/fit.json')
    base=fit['model']['base']
    assert base=={k:old['model'][k] for k in ['before','frozen']}
    retained=[(encode(base,r['text']),r['truth']) for v in old['probes'].values() for r in v]
    assert len(retained)==196 and len(fit['decks'])==8 and len(fit['model']['states'])==len(fit['metrics'])==64
    exams={}
    for g,tails,swap,x,y in product(range(3),TRANSFER,(0,1),(0,1),(0,1)):
        text=make(g,tails,swap,x,y)
        exams[text]=(g,x,y,encode(base,text))
    assert len(exams)==96
    for turn in range(8):
        rng=np.random.default_rng(8261750+turn)
        pack=[]
        for g,tails in product(range(3),TEACH):
            rev,left=rng.integers(0,2,2).tolist()
            pack.append((make(g,tails,rev,left,1-left),g,left))
        rng.shuffle(pack)
        assert fit['decks'][turn]==[x[0] for x in pack]
        assert all(text not in exams for text,_,_ in pack)
        inputs=[encode(base,text) for text,_,_ in pack]
        lex=sorted(set().union(*(z[3] for z in inputs)))
        matrix=np.asarray([[z[3][k] for k in lex] for z in inputs],float)
        free=matrix.copy()
        free[:,[k in base['before'] for k in lex]]=0
        size=np.count_nonzero(free,axis=0)
        sparse=np.zeros_like(free)
        valid=[col for col in range(len(lex)) if size[col]>=2 and np.any(np.all(free==-free[:,col:col+1],axis=0))]
        for ix,row in enumerate(free):
            possible=[c for c in valid if row[c]]
            if possible:
                cutoff=max(size[c] for c in possible)
                for c in possible:
                    if size[c]==cutoff:
                        sparse[ix,c]=row[c]
        def choose(mat):
            norms=[max(math.sqrt(sum(c*c for c in vec)),1e-15) for vec in mat]
            sim=[[round(1e6*abs(float(x@y))/(norms[i]*norms[j])) for j,y in enumerate(mat)] for i,x in enumerate(mat)]
            selected=[]
            for _ in range(3):
                def coverage(i):
                    return sum(max(row[c] for c in selected+[i]) for row in sim)
                selected.append(max((i for i in range(len(pack)) if i not in selected),key=coverage))
            return selected
        picked=choose(sparse)
        legacy=choose(free)
        tab=sorted(next(i for i,r in enumerate(pack) if r[1]==cat) for cat in range(3))
        for code in range(8):
            index=8*turn+code
            states=fit['model']['states'][index]
            assert set(states)==set(READERS)
            for m in READERS:
                chosen={'frozen':[],'order':[0,1,2],'table':tab,'prior':legacy}.get(m,picked)
                covered=set()
                delta=np.zeros(len(lex))
                lookup={}
                traces=[]
                for i in chosen:
                    _,group,left=pack[i]
                    covered.add(group)
                    target=left^((code>>group)&1)
                    updated=0
                    combine=m in ('add','prior')
                    old_score=inputs[i][4]
                    offset_score=float(matrix[i]@delta)
                    value=round((old_score+offset_score)*1e6) if combine else (round(offset_score*1e6) or round(old_score*1e6))
                    sign=1 if target==inputs[i][1] else -1
                    if m=='table':
                        for offset,token in enumerate(TAGS[group]):
                            lookup[token]=int(offset==((code>>group)&1))
                    elif m not in ('skip','prior') or sign*value<=0:
                        direction=free[i] if m in ('prior','all') else sparse[i]
                        if direction.any():
                            correction=sign-(old_score if combine else 0)-offset_score
                            delta=delta+direction*(correction/float(direction@direction))
                            updated=1
                    traces.append([i,value,target,updated,round(old_score*1e6),sign])
                state=states[m]
                assert state['trace']==traces and state['lookup']==lookup and state['combine']==(m in ('add','prior'))
                assert set(state['delta'])<=set(lex)
                assert np.max(abs(delta-[state['delta'].get(k,0) for k in lex]))<1e-10
                misses=[(cat,'原名' in text) for text,(cat,x,y,record) in exams.items() if vote(record,state)!=(x,y)[(code>>cat)&1]]
                lost=sum(vote(r,states['frozen'])==y and vote(r,state)!=y for r,y in retained)
                assert fit['metrics'][index][m]==dict(missed=len(misses),noquery=sum(c not in covered for c,_ in misses),
                        groups=len(covered),changes=sum(z[3] for z in traces),damage=lost,alias=sum(v for c,v in misses),
                        positive=sum(z[4]*z[5]>0 for z in traces),negative=sum(z[4]*z[5]<0 for z in traces))
    return exams


def audit(root):
    fit=read(root/'fit.json')
    exams=verify_fit(fit)
    panels={str(n)+'_'+tag:[6261700+n,n,k,64] for n,k in [(6,9),(8,12),(12,18)] for tag in ('clean','false')}
    panels['live']=[7261700,6,9,8]
    checks={}
    assert panels==fit['panels']
    rows=read(root/'decisions.json.gz')
    slots=[[[18,26,34],[18,26,35],[19,26,34],[17,26,34],[16,26,34],[18,24,35],[18,27,35],[18,25,35]],
           [[19,24,34],[19,24,35],[16,24,34],[18,24,34],[17,24,34],[19,26,35],[19,25,35],[19,27,35]]]
    groups={}
    for turn,key in enumerate(('282000','283000')):
        data=read(root/(key+'.json.gz'))
        assert data['items']==slots[turn][::1-2*turn] and data['seed']==int(key)
        assert data['nets']==fit['model']
        table=read(ROOT.parent/'multiedit_1368/results'/(key+'.json.gz'))['nets']['prob']
        assert all((x>=.5)==(i//4==i%4) for i,x in enumerate(table))
        for name,args in panels.items():
            label=key+'/'+name
            n=args[1]
            bits=np.asarray(list(product((0,1),repeat=n)),bool)
            totals={m:Counter() for m in NAMES}
            reads=faults=changes=0
            assert len(rows[label])==len(data['panels'][name])==args[3]
            for j,(old,now,bad,obs) in enumerate(scenes(*args)):
                if name=='live':
                    assert readout(data['first'][-1],j)==old and readout(data['edits'][-1],j)==now
                raw=data['panels'][name][j]
                assert set(raw)==set(NAMES)|{'reports','confirmed','votes'}
                rng=np.random.default_rng(args[0]+10000+j)
                order=rng.permutation(len(obs))
                controls=rng.integers(0,[3,4,2,2],size=(len(obs),4)).tolist()
                q=rng.choice(n,3,replace=False).tolist()
                assert raw['confirmed']==[[i,int(i not in bad)] for i in q]
                valid=bits[np.all(bits[:,q]==[i in bad for i in q],axis=1)]
                world=np.where(valid,old,now)
                answers=[]
                senders=[]
                fact=[]
                said=[]
                votes=[]
                assert len(raw['reports'])==len(raw['votes'])==len(obs)
                for i,l in enumerate(order):
                    a,b,y=obs[l]
                    sender=i%3
                    stated=int(y!=(sender==0 and (name=='live' or name.endswith('_false'))))
                    cat,h,reverse,earlier=controls[i]
                    xy=[stated,earlier][::1-2*((j>>cat)&1)]
                    sentence=make(cat,TRANSFER[h],reverse,*xy)
                    assert raw['reports'][i]==[a,b,sender,sentence]
                    language=fit['model']['states'][j]
                    expected_votes={m:vote(exams[sentence][-1],language[m]) for m in READERS}
                    assert expected_votes==raw['votes'][i]
                    fact.append(y)
                    said.append(stated)
                    votes.append(expected_votes)
                    answers.append(world[:,a]==world[:,b])
                    senders.append(sender)
                expected=np.array(answers)
                result={}
                for m in NAMES:
                    err=miss=0
                    if m=='trusted':
                        remain=valid
                    else:
                        predictions=said if m=='literal' else [z[m] for z in votes]
                        if m in READERS:
                            err=int(np.count_nonzero(np.array(predictions)!=fact))
                            miss=int(np.count_nonzero(np.array(predictions)!=said))
                        violations=expected!=np.array(predictions)[:,None]
                        mask=sum(violations[who::3].any(0) for who in range(3))<=1
                        remain=valid[mask]
                    undo=np.flatnonzero(remain.all(0)).tolist() if len(remain) else []
                    assert raw[m]==dict(undo=undo,possible=len(remain))
                    result[m]=dict(complete=int(undo==sorted(bad)),rejected=int(len(remain)==0),ambiguous=int(len(remain)>1),
                                   wrong=sum(i not in bad for i in undo),missing=sum(i not in undo for i in bad),
                                   correct=sum(i in bad for i in undo),errors=err,misread=miss)
                    totals[m].update(result[m])
                count=errors=0
                ends={}
                if name=='live':
                    for arm in ('frozen','active'):
                        trace=dict(data,**data['branches'][arm])
                        length,fault,last=inspect(trace,j,old,now,raw[arm]['undo'])
                        ends[arm]=last
                        count+=length
                        errors+=fault
                change=int(raw['frozen']['undo']!=raw['active']['undo'])
                assert rows[label][j]==dict(methods=result,faults=errors,checks=count,final=ends,change=change)
                reads+=count
                faults+=errors
                changes+=change
            groups[label]=dict(methods=totals,reads=reads,faults=faults,change=changes)
            x=totals['active']
            z=totals['frozen']
            checks[label+'/safe']=x['wrong']==x['rejected']==0
            checks[label+'/gain']=x['complete']>z['complete'] and x['missing']<z['missing']
            if name=='live':
                checks[label+'/live']=faults==0 and changes>0
            else:
                checks[label+'/literal']=20*x['complete']>=19*totals['literal']['complete']
    turns=[]
    for i in range(8):
        group=fit['metrics'][8*i:8*i+8]
        counts={m:{k:sum(case[m][k] for case in group) for k in group[0][m]} for m in READERS}
        turns.append(counts)
        r=counts['active']
        checks[str(i)+'/coverage']=all(z['active']['groups']==3 and z['active']['damage']==0 for z in group) and r['positive']>0 and r['negative']>0
        checks[str(i)+'/normal']=r['missed']-r['alias']<=14
        checks[str(i)+'/alias']=r['alias']<=4
        checks[str(i)+'/transfer']=all(r['missed']<=counts[m]['missed'] for m in ['order','prior','all','add'])
    checks['confirmation']=sum(x['active']['missed']-x['skip']['missed'] for x in fit['metrics'])<0
    assert set(rows)==set(groups)
    assert read(root/'score.json')==dict(groups=groups,turns=turns,checks=checks,keep=all(checks.values()))
    print('Verified recurring fragment selection, all personal updates, paired branches and replay.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
