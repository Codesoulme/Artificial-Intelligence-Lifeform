"""Verify the learner with explicit feature vectors and the actions by enumeration."""
from pathlib import Path
from itertools import product
from collections import Counter
import sys
import numpy as np
from train import ROOT,read,TAGS,TRAIN,POOL,HISTORY,REWRITE,COMPOSE
from multiedit_1368.audit import scenes,inspect,readout
READERS=['frozen','pooled','current','self','active','lookup']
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


def mask(clause):
    s=clause.split('「')
    return '※'.join([s[0]]+[z.split('」')[1] for z in s[1:]])


def selected(model,clause):
    result={m:choices(clause,w)[1]['active'] for m,w in model['weights'].items()}
    result['lookup']=model['lookup'].get(mask(clause),result['frozen'])
    return result


def inputs(model,sentence):
    sections=sentence[:-1].split('，')
    ordered=[positions(s[:-2])[0] for s in sections]
    targets=[selected(model,s[:-2]) for s in sections]
    result={}
    for m in READERS:
        parts=['「'+names[loc[m]]+'」'+part[-2:] for part,names,loc in zip(sections,ordered,targets)]
        result[m]=encode(model['base'],'，'.join(parts)+'。')
    return result


def verify_fit(fit):
    prior=read(ROOT.parent/'mention_1376/results/fit.json')['model']
    model=fit['model']
    assert model['base']==prior['base'] and model['states']==prior['states']
    assert model['weights']['frozen']==prior['rank']
    modes=READERS[1:-1]
    ballots={m:{} for m in modes}
    eligible=informative=0
    assert len(fit['history'])==384
    for j,(old,now,bad,obs) in enumerate(scenes(8461770,6,9,384)):
        rec=fit['history'][j]
        person=8*((j//4)%8)+[0,3,5,6][j%4]
        rng=np.random.default_rng(8561770+j)
        picked=rng.choice(6,3,replace=False).tolist()
        known={k:(old[k] if k in bad else now[k]) for k in picked}
        senders=rng.permutation([0,0,0,0,0,1,1,2,2]).tolist()
        params=rng.integers(0,[3,8,2,2],size=(9,4)).tolist()
        items=[]
        for (a,b,y),s,(g,h,swap,backup) in zip(obs,senders,params,strict=True):
            pair=[int(y!=(s==0)),backup][::1-2*((person>>g)&1)]
            fmt=HISTORY[h]
            text=make(g,(fmt,fmt),swap,*pair)
            items.append([a,b,s,text])
            if a not in known or b not in known:
                continue
            eligible+=1
            segments=text[:-1].split('，')
            if segments[0][-2:]==segments[1][-2:]:
                continue
            answers=[]
            for i in (0,1):
                parts=['「'+positions(part)[0][i]+'」'+part[-2:] for part in segments]
                feat=encode(model['base'],'，'.join(parts)+'。')
                answers.append(vote(feat,model['states'][person]))
            if len(set(answers))==1:
                continue
            informative+=1
            key=mask(segments[0][:-2])
            assert key==mask(segments[1][:-2])
            reference=int(known[a]==known[b])
            own=answers[choices(segments[0][:-2],prior['rank'])[1]['active']]
            for m in modes:
                label={'current':int(now[a]==now[b]),'self':own}.get(m,reference)
                ballots[m].setdefault(key,[0,0,0])[s]+=[1,-1][answers.index(label)]
        assert rec==dict(person=person,checked=[list(kv) for kv in known.items()],now=now,items=items)
    rules={m:{} for m in modes}
    support={}
    for fmt in HISTORY:
        text=fmt.format('明','暗')
        names,coords,_=positions(text)
        support[mask(text)]=(coords,names.index('明'))
    assert len(support)==8
    evidence={}
    for m in modes:
        for key,values in ballots[m].items():
            counts=[sum(values)] if m=='pooled' else values
            for index,factor in enumerate([1,-1]):
                if sum(v*factor>0 for v in counts)>len(counts)/2:
                    rules[m][key]=index
        evidence[m]=dict(learned=len(rules[m]),wrong=sum(support[k][1]!=v for k,v in rules[m].items()))
        updated=model['weights'][m]
        vocab=set(prior['rank'])
        residual=Counter(updated)
        residual.subtract(prior['rank'])
        for key,i in rules[m].items():
            coords=support[key][0]
            d=Counter(coords[i])
            d.subtract(coords[1-i])
            vocab.update(d)
            err=sum(updated[k]*v for k,v in d.items())-1
            for k,v in d.items():
                residual[k]+=err*v
        assert set(updated)==vocab and all(abs(x)<1e-8 for x in residual.values())
    assert model['lookup']==rules['active']
    assert fit['signal']==dict(rules=rules,ballots=ballots,eligible=eligible,informative=informative)
    assert len({mask(z.format('明','暗')) for z in HISTORY+REWRITE+COMPOSE})==24
    accuracy={}
    checks={'evidence':evidence['active']['learned']>6 and not evidence['active']['wrong']}
    for family,items in dict(history=HISTORY,old=TRAIN+POOL,compose=COMPOSE,rewrite=REWRITE).items():
        tests=[]
        for fmt in items:
            clause=fmt.format('晨光印','绢云簿','空白项')
            y=positions(clause)[0].index('晨光印')
            tests.append(dict(text=clause,gold=y,votes=selected(model,clause)))
        assert fit['tests'][family]==tests
        accuracy[family]={m:sum(x['votes'][m]==x['gold'] for x in tests) for m in READERS}
        if family=='old':
            checks['retain']=not any(x['votes']['active']!=x['gold']==x['votes']['frozen'] for x in tests)
    r,c=accuracy['rewrite'],accuracy['compose']
    checks['transfer']=r['active']>=7 and c['active']>=7 and r['active']+c['active']>max(r[m]+c[m] for m in READERS if m!='active')
    return evidence,accuracy,checks


def audit(root):
    fit=read(root/'fit.json')
    evidence,accuracy,checks=verify_fit(fit)
    pool=REWRITE+COMPOSE
    panels={str(n)+'_'+tag:[6461700+n,n,k,32] for n,k in [(6,9),(8,12),(12,18)] for tag in ('clean','false')}
    panels['live']=[7461700,6,9,8]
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
                person=8*(j//4)+[1,2,4,7][j%4]
                assert raw['person']==person
                assert set(raw)==set(NAMES)|{'reports','confirmed','votes','person'}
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
                    xy=[stated,earlier][::1-2*((person>>cat)&1)]
                    sentence=make(cat,(pool[h],pool[h2]),reverse,*xy)
                    assert raw['reports'][i]==[a,b,sender,sentence]
                    language=fit['model']['states'][person]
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
            if name=='live':
                checks[label+'/live']=faults==0 and changes>0 and x['missing']<z['missing'] and x['complete']>=z['complete']
            else:
                checks[label+'/paired']=(x['missing']<=z['missing'] and x['complete']>=z['complete'] and
                                         100*x['complete']>=95*totals['literal']['complete'])
        aggregate={}
        for method in ['frozen','active']:
            aggregate[method]=sum((groups[key+'/'+name]['methods'][method] for name in panels if name!='live'),Counter())
        post,pre=aggregate['active'],aggregate['frozen']
        checks[key+'/gain']=post['complete']>pre['complete'] and post['misread']<pre['misread'] and post['missing']<pre['missing']
    assert set(rows)==set(groups)
    assert read(root/'score.json')==dict(groups=groups,accuracy=accuracy,evidence=evidence,checks=checks,keep=all(checks.values()))
    print('Verified grounded evidence, all role updates, paired branches and replay.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
