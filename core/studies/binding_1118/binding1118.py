from collections import Counter
import re
import numpy as np
from stream1109 import ci,N
from boundary1117 import CHARS,phrases,vectors
from retrieve1107 import vocabulary

STYLE=(
 (('请回答@的问题','请回复@的提问','@需要答复','@的问题请回答'),('别回答@的问题','不用回复@的提问','@无需答复','@的问题仅作转述')),
 (('请回答@的提问','请回复@的问题','@的提问请回答','@的问题需要答复'),('别回答@的提问','不用回复@的问题','@的提问仅作转述','@的问题无需答复')),
 (('给@一个答案','请告诉@结果','@在等你的解答','@想听你的答复'),('不要给@答案','不必告诉@结果','只是复述@的话','@说不用答复')))
STYLES=('known','mixed','novel');METHODS=('bound','single','unbound','first','last')

def samples(table):
    rng=np.random.default_rng(111800);raw=vocabulary().reshape(96,10)
    texts=[''.join(CHARS[c] for c in row if c) for row in raw];records=[];targets=[];meta=[]
    for p in range(N):
        pool=np.flatnonzero(table[p]>=0);assert len(pool)==24
        for g,a in enumerate(rng.choice(pool,8,replace=False)):
            b=rng.choice(pool[table[p,pool]!=table[p,a]]);keys=(a,b)
            for s,(positive,negative) in enumerate(STYLE):
                questions=[who+'问“'+texts[k]+'”' for who,k in zip('丙丁',keys)]
                for ans in (0,1,-1):
                    orders=[(positive if ans==j else negative)[(g+p+j)%4].replace('@',who) for j,who in enumerate('丙丁')]
                    for r in (1,-1):
                        for h in (1,-1):
                            line='。'.join(questions[::r]+orders[::h])+'。'
                            records.append(line);targets.append(-1 if ans==-1 else keys[ans]);meta.append([p,g,s,ans,r,h])
    return dict(text=np.array(records),target=np.array(targets),meta=np.array(meta))

def counts(text,width):
    return Counter(text[j:j+k] for k in range(1,width+1) for j in range(len(text)-k+1))

def matrix(seq,vocab,width):
    x=np.zeros((len(seq),len(vocab)+1));x[:,-1]=1.
    for j,line in enumerate(seq):
        for t,n in counts(line,width).items():
            if t in vocab:x[j,vocab[t]]=n
    return x

def fit():
    result={}
    for width in (1,3):
        seq=[];y=[]
        for j,group in enumerate(STYLE[0]):
            for line in group:
                for who in '甲乙':
                    sentence=line.replace('@',who);seq.append(sentence.replace(who,'@'));y.append(1.-2*j)
        vocab=sorted(set().union(*(counts(t,width).keys() for t in seq)));x=matrix(seq,{v:i for i,v in enumerate(vocab)},width)
        w=x.T@np.linalg.solve(x@x.T+np.eye(len(seq)),np.array(y))
        result['v'+str(width)]=np.array(vocab);result['w'+str(width)]=w
    return result

def classify(model,seq,width):
    vocab={v:i for i,v in enumerate(model['v'+str(width)])}
    return matrix(seq,vocab,width)@model['w'+str(width)]

def predict(model,old,lines,tick):
    raw=vocabulary().reshape(96,10);addresses={''.join(CHARS[c] for c in row if c):j for j,row in enumerate(raw)}
    previous=vectors(phrases(raw,old['mask']))@old['weight']>0
    keys=[];inputs=[]
    for i,text in enumerate(lines):
        if i%128==0:tick()
        clauses=text.strip('。').split('。');asks=[];statements={}
        for clause in clauses:
            ask=re.fullmatch('([甲乙丙丁])问“([^”]+)”',clause)
            if ask:asks.append((ask[1],addresses[ask[2]]))
            else:
                who,=re.findall('[甲乙丙丁]',clause);statements[who]=clause.replace(who,'@')
        assert len(asks)==len(statements)==2
        inputs.extend(statements[who] for who,k in asks);keys.append([k for who,k in asks])
    phrases_,index=np.unique(inputs,return_inverse=True);keys=np.array(keys);out={}
    for width in (1,3):
        val=classify(model,phrases_,width)[index].reshape(-1,2)
        out['score'+str(width)]=val
        flag=val>0;which=flag.argmax(1)
        out['bound' if width==3 else 'single']=np.where(flag.sum(1)==1,keys[np.arange(len(keys)),which],-1)
    out['unbound']=np.where(out['score3'].mean(1)>0,keys[:,0],-1)
    for name,j in [('first',0),('last',1)]:out[name]=np.where(previous[keys[:,j]],keys[:,j],-1)
    return out

def stats(d,z,table):
    p,g,s,ans,r,h=d['meta'].T;target=d['target'];report={};passed=True
    for j,style in enumerate(STYLES):
        keep=s==j;ask=keep&(ans>=0);silent=keep&(ans<0);report[style]={}
        for k in METHODS:
            pred=z[k];ok=pred==target;assert np.all(table[p[pred>=0],pred[pred>=0]]>=0)
            right=ci(ok[ask].reshape(N,-1).mean(1));wrong=ci((~ok[silent]).reshape(N,-1).mean(1));allok=ci(np.all(ok[keep].reshape(N,8,12),axis=2).mean(1))
            good=right[0]>=.9 and allok[0]>=.9 and wrong[2]<.05
            report[style][k]=dict(right=right,wrong=wrong,allok=allok,missed=int(((pred<0)&ask).sum()),other=int(((pred>=0)&~ok&ask).sum()))
            if k=='bound':passed=passed and good
    logits=[[classify(fit(),group,3).tolist() for group in style] for style in STYLE]
    return dict(passed=bool(passed),results=report,logits=logits)
