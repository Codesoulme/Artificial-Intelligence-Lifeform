"""Verify language scores, noisy reports and the complete set of compatible states."""
from pathlib import Path
from itertools import product
from collections import Counter
import sys
import numpy as np
from train import ROOT,read
from askrepair_1369.audit import scenes,inspect,readout
from train import LESSONS,CONTROL,NEW
NAMES=('strict','one','sender','form','either','bare','trusted','oracle')


def language(fit):
    lex=sorted(fit['model'])
    w=np.asarray([fit['model'][k] for k in lex])
    def features(s):
        return Counter(s[i:j] for i in range(len(s)) for j in range(i+1,min(len(s),i+7)+1))
    x=[]
    y=[]
    words=('不同','相同')
    for old,final in LESSONS:
        for left,right in product(words,repeat=2):
            parts=[old+left,final+right]
            for t in [parts,parts[::-1]]:
                x.append(features('，'.join(t)+'。'))
                y.append(1 if right=='相同' else -1)
    assert len(x)==64 and set(lex)==set().union(*x)
    matrix=np.asarray([[row[k] for k in lex] for row in x],float)
    assert np.max(abs(matrix.T@(matrix@w-np.array(y))+w))<1e-8
    output={}
    probes=[]
    for pattern,which in CONTROL+NEW:
        for pair in product(words,repeat=2):
            s=pattern.format(*pair)
            f=features(s)
            assert f not in x and s not in output
            val=int(np.rint(1e6*np.array([f[k] for k in lex])@w))
            probes.append([s,int(pair[which]=='相同'),val])
            output[s]=val
    assert fit['probes']==probes
    return output


def audit(root):
    fit=read(root/'fit.json')
    scores=language(fit)
    panels={}
    for n,p in [(6,'six'),(8,'eight'),(12,'twelve')]:
        for c in ['base','one','sender','novel','two']:
            panels[p+'_'+c]=[5961700+n,n,3*n//2,96]
    panels['live']=[6961700,6,9,8]
    assert fit['panels']==panels
    rows=read(root/'decisions.json.gz')
    slots=[[[18,26,34],[18,26,35],[19,26,34],[17,26,34],[16,26,34],[18,24,35],[18,27,35],[18,25,35]],
           [[19,24,34],[19,24,35],[16,24,34],[18,24,34],[17,24,34],[19,26,35],[19,25,35],[19,27,35]]]
    groups={}
    checks={}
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
            reads=faults=mistakes=misreads=ties=0
            assert len(rows[label])==len(data['panels'][name])==args[3]
            for j,(old,now,bad,obs) in enumerate(scenes(*args)):
                if name=='live':
                    assert readout(data['first'][-1],j)==old and readout(data['edits'][-1],j)==now
                    kind=['sender','novel'][j%2]
                else:
                    kind=name.split('_')[1]
                raw=data['panels'][name][j]
                assert set(raw)==set(NAMES)|{'reports','confirmed'}
                rng=np.random.default_rng(args[0]+10000+j)
                idx=rng.permutation(len(obs))
                replacements=rng.choice(6,2,replace=False)
                line=int(rng.integers(len(obs)))
                past=rng.integers(2,size=len(obs))
                direct=rng.choice(n,3,replace=False).tolist()
                assert raw['confirmed']==[[q,int(q not in bad)] for q in direct]
                world=np.where(bits,old,now)
                anchored=np.all(bits[:,direct]==np.array([q in bad for q in direct]),axis=1)
                sender,form=[],[]
                conflicts=[]
                err=miss=tie=0
                assert len(raw['reports'])==len(obs)
                for i,(a,b,who,s,v) in enumerate(raw['reports']):
                    block,col=divmod(i,3)
                    group=(block+col)%3
                    assert who==col and (a,b)==obs[idx[i]][:2]
                    actual=obs[idx[i]][2]
                    stated=1-actual if (kind=='sender' and col==0) or (kind=='one' and i==line) else actual
                    fmt,slot=NEW[replacements[group]] if group<{'novel':1,'two':2}.get(kind,0) else CONTROL[group]
                    value=['不同','相同']
                    parts=[value[stated],value[past[i]]]
                    assert s==fmt.format(*parts[::1-2*slot]) and scores[s]==v
                    sender.append(col)
                    form.append(group)
                    conflicts.append((world[:,a]==world[:,b])!=(v>0))
                    err+=int((v>0)!=actual)
                    miss+=int((v>0)!=stated)
                    tie+=int(v==0)
                matrix=np.asarray(conflicts)
                def admissible(category):
                    indices=np.array(category)
                    return np.stack([~matrix[indices==k].any(0) for k in range(3)]).sum(0)>=2
                src,phr=admissible(sender),admissible(form)
                masks=dict(sender=src,form=phr,either=src|phr,bare=src|phr,
                           strict=~matrix.any(0),one=matrix.sum(0)<=1,trusted=np.ones(len(bits),bool),
                           oracle=np.all([(world[:,a]==world[:,b])==y for a,b,y in obs],axis=0))
                result={}
                for m,mask in masks.items():
                    valid=bits[mask if m=='bare' else mask&anchored]
                    undo=np.flatnonzero(valid.all(0)).tolist() if len(valid) else []
                    assert raw[m]==dict(undo=undo,possible=len(valid))
                    result[m]=dict(complete=int(undo==sorted(bad)),rejected=int(len(valid)==0),ambiguous=int(len(valid)>1),
                               wrong=sum(i not in bad for i in undo),missing=sum(i not in undo for i in bad),
                               correct=sum(i in bad for i in undo))
                    totals[m].update(result[m])
                count,f,end=inspect(data,j,old,now,raw['either']['undo']) if name=='live' else (0,0,None)
                assert rows[label][j]==dict(methods=result,errors=err,misread=miss,zeros=tie,faults=f,checks=count,final=end)
                faults+=f
                reads+=count
                mistakes+=err
                misreads+=miss
                ties+=tie
            groups[label]=dict(methods=totals,reads=reads,faults=faults,errors=mistakes,misread=misreads,zeros=ties)
            x=totals['either']
            checks[label+'/safe']=x['wrong']==x['rejected']==0
            if name=='live':
                checks[label+'/live']=faults==0 and x['correct']!=0
            else:
                y=totals['trusted']
                checks[label+'/trusted']=y['complete']<=x['complete'] and x['missing']<=y['missing']
        for p in ('six','eight','twelve'):
            prefix=key+'/'+p+'_'
            def total(m,conditions):
                return sum((groups[prefix+c]['methods'][m] for c in conditions),Counter())
            x,y=[total(m,['base','one','sender','novel','two']) for m in ('either','trusted')]
            checks[prefix+'gain']=x['complete']>y['complete'] and x['missing']<y['missing']
            x,y,z,w=[total(m,['novel','sender']) for m in ('either','one','sender','form')]
            checks[prefix+'matched']=x['wrong']<y['wrong'] and x['complete']>=z['complete'] and x['complete']>=w['complete']
    bad_read=[(v>0)!=y for text,y,v in fit['probes']]
    checks['language']=sum(bad_read[:12])==0 and sum(bad_read[12:])<=2
    assert set(rows)==set(groups)
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified reports, fitted character features, source groups and reads.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
