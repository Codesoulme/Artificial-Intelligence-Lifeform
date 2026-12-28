"""Verify the learner with explicit feature vectors and the actions by enumeration."""
from pathlib import Path
from itertools import product
from collections import Counter
import sys
import numpy as np
from train import ROOT,read,TAGS,TRAIN,FRAMES
from multiedit_1368.audit import scenes,inspect,readout
READERS=['frozen','first','last','rule','active']
NAMES=READERS+['trusted','literal']
VALUES=['不同','相同']


def make(g,tails,swap,x,y):
    a,b=TAGS[g]
    parts=[tails[0].format(a,b,"旁列")+VALUES[x],tails[1].format(b,a,"旁列")+VALUES[y]]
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


def positions(clause):
    parts=clause.split('「')
    names=[]
    words=[parts[0]]
    for part in parts[1:]:
        name,end=part.split('」')
        names.append(name)
        words.append(end)
    vectors=[]
    rules=[]
    for i in range(len(names)):
        left='※'.join(words[:i+1])
        right='※'.join(words[i+1:])
        vec={side+z for side,z in [('L',left[k:]) for k in range(max(0,len(left)-6),len(left))]+
                                    [('R',right[:k]) for k in range(1,min(len(right),6)+1)]}
        vectors.append(vec)
        score=int(left[-2:] in ['现名','现用','改为','改称'])-int(left[-2:] in ['原名','曾用','旧称','原为'])
        if left.rfind('“')>left.rfind('”') or left.rfind('（')>left.rfind('）'):
            score-=1
        rules.append(score)
    return names,vectors,rules


def choices(text,weights):
    names,feats,heuristic=positions(text)
    scores=[round(sum(weights.get(k,0) for k in sorted(row))*1e6) for row in feats]
    return names,dict(active=max(range(len(names)),key=scores.__getitem__),first=0,
                      last=len(names)-1,rule=max(range(len(names)),key=heuristic.__getitem__)),scores


def inputs(model,sentence):
    sections=sentence[:-1].split('，')
    menu=[choices(z[:-2],model['rank']) for z in sections]
    out={}
    for m in READERS:
        current=[]
        for text,(names,pick,_) in zip(sections,menu):
            current.append(text if len(names)==1 or m=='frozen' else '「'+names[pick[m]]+'」'+text[-2:])
        out[m]=encode(model['base'],'，'.join(current)+'。')
    return out


def verify_fit(fit):
    prior=read(ROOT.parent/'recurring_1375/results/fit.json')['model']
    model=fit['model']
    assert model['base']==prior['base'] and model['states']==[s['active'] for s in prior['states']]
    assert len(TRAIN)==len(set(TRAIN))==16
    assert not set(TRAIN).intersection(z for group in FRAMES.values() for z in group)
    w=model['rank']
    residual=Counter(w)
    vocab=set()
    labels=[]
    for fmt in TRAIN:
        names,x,_=positions(fmt.format('石','竹'))
        gold=names.index('石')
        labels.append(gold)
        assert len(names)==2
        vocab.update(x[0]|x[1])
        d=Counter(x[gold])
        d.subtract(x[1-gold])
        error=sum(w[k]*v for k,v in d.items())-1
        for k,v in d.items():
            residual[k]+=error*v
    assert sum(labels)==8 and vocab==set(w) and all(abs(c)<1e-8 for c in residual.values())
    metrics={}
    checks={}
    for family,frames in dict(train=TRAIN,**FRAMES).items():
        rs=[]
        ps=[]
        targets=[('石','竹','木')] if family=='train' else [('薄雾','潮汐档','河畔工坊'),('潮汐档','薄雾','河畔工坊')]
        for fmt in frames:
            for triple in targets:
                text=fmt.format(*triple)
                names,selected,vals=choices(text,w)
                rs.append(dict(text=text,gold=names.index(triple[0]),picks=selected,scores=vals))
            if family=='train':
                continue
            for g,swap,x in product(range(3),[0,1],[0,1]):
                sentence=make(g,(fmt,fmt),swap,x,1-x)
                features=inputs(model,sentence)
                votes={m:[vote(features[m],state) for state in model['states']] for m in READERS}
                truth=[(x,1-x)[j//(2**g)%2] for j in range(64)]
                ps.append(dict(text=sentence,truth=truth,votes=votes))
        assert fit['roles'][family]==rs
        metrics['roles/'+family]=dict(n=len(rs),correct={m:sum(r['picks'][m]==r['gold'] for r in rs) for m in READERS[1:]})
        if family!='train':
            assert fit['personal'][family]==ps
            metrics['personal/'+family]=dict(n=len(ps)*64,correct={
                m:sum(int(np.equal(r['votes'][m],r['truth']).sum()) for r in ps) for m in READERS})
    for k,v in metrics.items():
        checks[k]=v['correct']['active']>=v['n']*(1 if k.split('/')[1] in ['old','single','train'] else .95)
    for domain in ('roles','personal'):
        total=sum((Counter(metrics[domain+'/'+f]['correct']) for f in ('rename','quote','three')),Counter())
        checks[domain+'/control']=all(total['active']>total[m] for m in ['first','last']+(['frozen'] if domain=='personal' else [])) and total['active']>=total['rule']
    return metrics,checks


def audit(root):
    fit=read(root/'fit.json')
    metrics,checks=verify_fit(fit)
    pool=sum((FRAMES[k] for k in ['single','old','rename','quote','three']),[])
    assert len(pool)==len(set(pool))==16
    panels={str(n)+'_'+tag:[6361700+n,n,k,64] for n,k in [(6,9),(8,12),(12,18)] for tag in ('clean','false')}
    panels['live']=[7361700,6,9,8]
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
                controls=rng.integers(0,[3,16,16,2,2],size=(len(obs),5)).tolist()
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
                    cat,h,h2,reverse,earlier=controls[i]
                    xy=[stated,earlier][::1-2*((j>>cat)&1)]
                    sentence=make(cat,(pool[h],pool[h2]),reverse,*xy)
                    assert raw['reports'][i]==[a,b,sender,sentence]
                    language=fit['model']['states'][j]
                    features=inputs(fit['model'],sentence)
                    expected_votes={m:vote(features[m],language) for m in READERS}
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
    assert set(rows)==set(groups)
    assert read(root/'score.json')==dict(groups=groups,metrics=metrics,checks=checks,keep=all(checks.values()))
    print('Verified masked contexts, all personal updates, paired branches and replay.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
