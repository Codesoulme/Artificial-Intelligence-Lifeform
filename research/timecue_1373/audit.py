"""Independently check fitted normal equations, sender exclusions and both state branches."""
from pathlib import Path
from itertools import product
from collections import Counter
import sys
import numpy as np
from train import ROOT,read,CASES
from wordfault_1372.train import LESSONS,CONTROL,NEW
from multiedit_1368.audit import scenes,inspect,readout
READERS=['frozen','refit','before','after','opposite']
NAMES=READERS+['either','trusted','literal','oracle']
VALUES=['不同','相同']


def pieces(text,width):
    return Counter(text[i:j] for i in range(len(text)) for j in range(i+1,min(len(text),i+width)+1))


def arrangements(family):
    if family=='old':
        return CONTROL+NEW
    roots=[(y,x) for x,y in LESSONS] if family=='train' else list(product(*CASES[family]))
    out=[]
    for new,old in roots:
        pair=[(new+'{}，'+old+'{}。',0),(old+'{}，'+new+'{}。',1)]
        out.extend(pair[::-1] if family=='train' else pair)
    return out


def data(family):
    for fmt,k in arrangements(family):
        for x,y in product(VALUES,repeat=2):
            yield fmt.format(x,y),int((x,y)[k]=='相同')


def features(text,paired):
    if not paired:
        return pieces(text,7)
    left,right=[s[:-2] for s in text.rstrip('。').split('，')]
    row=pieces(left,3)
    row.subtract(pieces(right,3))
    return row


def verify_language(fit):
    prior=read(ROOT.parent/'wordfault_1372/results/fit.json')
    assert fit['model']['frozen']==prior['model']
    prompt='这次比对显示不同，上回给的结论是相同。'
    assert set(fit['model'])==set(READERS)
    for method,model in fit['model'].items():
        paired=method not in ('frozen','refit')
        rows=list(data('train'))
        if method not in ('frozen','before'):
            rows.append((prompt,int(method=='opposite')))
        residual=Counter(model)
        seen=set()
        for sentence,truth in rows:
            left,right=[VALUES.index(s[-2:]) for s in sentence[:-1].split('，')]
            if paired and left==right:
                continue
            target=2*int(left==truth)-1 if paired else 2*truth-1
            vector=features(sentence,paired)
            seen.update(vector)
            error=sum(model[k]*v for k,v in vector.items())-target
            for token,number in vector.items():
                residual[token]+=error*number
        assert set(model)==seen and max(map(abs,residual.values()))<1e-8
    metrics={}
    checks={}
    lookup={}
    total=Counter()
    for family in ['train','old','near','far','trap']:
        fail={m:set() for m in READERS}
        records=fit['probes'][family]
        for row,(sentence,y) in zip(records,data(family),strict=True):
            assert sentence not in lookup
            scores={}
            predictions={}
            vals=[int(w.endswith('相同')) for w in sentence[:-1].split('，')]
            for m in READERS:
                paired=m not in ['frozen','refit']
                f=features(sentence,paired)
                w=fit['model'][m]
                scores[m]=round(sum(w.get(k,0.)*v for k,v in f.items())*1000000)
                if not paired:
                    out=int(scores[m]>0)
                elif vals[0]!=vals[1] and not scores[m]:
                    out=predictions['frozen']
                else:
                    out=vals[int(scores[m]<0)]
                predictions[m]=out
                if out!=y:
                    fail[m].add(sentence)
            assert row==dict(text=sentence,truth=y,scores=scores,votes=predictions)
            lookup[sentence]=(y,predictions)
        metrics[family]={m:len(records)-len(fail[m]) for m in READERS}
        if family in ['train','old']:
            checks[family+'/retain']=fail['after']<=fail['before']&fail['frozen']
            if family=='old':
                checks['fixes']=len(fail['frozen'])==2 and not fail['after']&fail['frozen']
        else:
            total.update(metrics[family])
            checks[family+'/reading']=len(fail['after'])<=min(2,len(fail['refit']),len(fail['before']))
    checks['transfer']=all(total[m]<total['after'] for m in ['opposite','refit','before'])
    assert len(lookup)==196
    return metrics,checks,lookup


def audit(root):
    fit=read(root/'fit.json')
    language,checks,lookup=verify_language(fit)
    panels={}
    for n in [6,8,12]:
        for f in ('near','far','trap'):
            for tag in ('clean','false'):
                panels[str(n)+'_'+f+'_'+tag]=[6061700+n,n,n*3//2,64]
    panels['live']=[7061700,6,9,8]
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
                    family,tag='near','false'
                else:
                    family,tag=name.split('_')[1:]
                raw=data['panels'][name][j]
                assert set(raw)==set(NAMES)|{'reports','confirmed','votes'}
                rng=np.random.default_rng(args[0]+10000+j)
                order=rng.permutation(len(obs))
                choice=rng.integers(8,size=len(obs))
                earlier=rng.integers(2,size=len(obs))
                q=rng.choice(n,3,replace=False).tolist()
                assert raw['confirmed']==[[i,int(i not in bad)] for i in q]
                valid=bits[np.all(bits[:,q]==[i in bad for i in q],axis=1)]
                world=np.where(valid,old,now)
                menus=arrangements(family)
                answers=[]
                senders=[]
                templates=[]
                fact=[]
                said=[]
                votes=[]
                assert len(raw['reports'])==len(raw['votes'])==len(obs)
                for i,l in enumerate(order):
                    a,b,y=obs[l]
                    sender=i%3
                    stated=int(y!=(sender==0 and tag=='false'))
                    fmt,k=menus[choice[i]]
                    pair=[VALUES[stated],VALUES[earlier[i]]]
                    sentence=fmt.format(*pair[::1-2*k])
                    assert raw['reports'][i]==[a,b,sender,sentence]
                    assert lookup[sentence]==(stated,raw['votes'][i])
                    fact.append(y)
                    said.append(stated)
                    votes.append(lookup[sentence][1])
                    answers.append(world[:,a]==world[:,b])
                    senders.append(sender)
                    templates.append(int(choice[i]))
                expected=np.array(answers)
                def fits(matrix,groups):
                    mismatch=np.zeros(len(world),int)
                    for cat in set(groups):
                        mismatch+=matrix[np.array(groups)==cat].any(0)
                    return mismatch<2
                result={}
                for m in NAMES:
                    err=miss=0
                    if m=='trusted':
                        remain=valid
                    elif m=='oracle':
                        remain=valid[np.all(expected==np.array(fact)[:,None],axis=0)]
                    else:
                        col='after' if m=='either' else m
                        predictions=said if m=='literal' else [z[col] for z in votes]
                        if m in READERS:
                            err=int(np.count_nonzero(np.array(predictions)!=fact))
                            miss=int(np.count_nonzero(np.array(predictions)!=said))
                        violations=expected!=np.array(predictions)[:,None]
                        mask=fits(violations,senders)
                        if m=='either':
                            mask|=fits(violations,templates)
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
                    for arm in ('before','after'):
                        trace=dict(data,**data['branches'][arm])
                        length,fault,last=inspect(trace,j,old,now,raw[arm]['undo'])
                        ends[arm]=last
                        count+=length
                        errors+=fault
                change=int(raw['before']['undo']!=raw['after']['undo'])
                assert rows[label][j]==dict(methods=result,faults=errors,checks=count,final=ends,change=change)
                reads+=count
                faults+=errors
                changes+=change
            groups[label]=dict(methods=totals,reads=reads,faults=faults,change=changes)
        live=groups[key+'/live']
        pre,post=live['methods']['before'],live['methods']['after']
        checks[key+'/live']=live['change']>0 and pre['misread']>0 and live['faults']==post['wrong']==0 and pre['missing']>post['missing']
        for f in ['near','far','trap']:
            for condition in ['clean','false']:
                sub=f+'_'+condition
                def sums(method):
                    return sum((groups[key+'/'+str(size)+'_'+sub]['methods'][method] for size in [6,8,12]),Counter())
                post,pre,full=map(sums,['after','before','refit'])
                checks[key+'/'+sub]=(post['wrong']==post['rejected']==0 and
                          min(pre['missing'],full['missing'])>=post['missing'] and
                          max(pre['complete'],full['complete'])<=post['complete'])
                if sub=='near_false':
                    checks[key+'/benefit']=pre['complete']<post['complete'] and pre['missing']>post['missing']
    assert set(rows)==set(groups)
    assert read(root/'score.json')==dict(groups=groups,language=language,checks=checks,keep=all(checks.values()))
    print('Verified all sentence updates, both memory branches and all compatible states.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
