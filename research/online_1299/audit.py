"""Verify decisions via the two distinguishable orientations and direct condition labels."""
from pathlib import Path
from itertools import permutations
import random
import sys
from train import ROOT,read,load


def audit(root):
    fit=read(root/'fit.json')
    rng=random.Random(1299)
    assert fit['vocab']==[1,3,5,15] and len(fit['streams'])==24
    for p,episode in zip(permutations(range(4)),fit['streams']):
        seq=[]
        for _ in range(5):
            z=[0,1,3,5,15]
            rng.shuffle(z)
            seq+=z
        assert seq==episode['source']
        assert episode['target']==[int(''.join(f'{s:04b}'[i] for i in p),2) for s in seq]
    rows=read(root/'decisions.json.gz')
    report=read(root/'score.json')
    assert len(rows)==3840
    groups={}
    checks={}
    names=['robust','strict','first','none','local','frozen']
    for seed in ('282000','283000'):
        data=read(root/(seed+'.json.gz'))
        raw=load(seed+'.json.gz')['groups'][0]['steps'][34]['reads']
        assert len(data['rows'])==1920 and len(data['memories'])==8
        for j,r in enumerate(raw):
            mem=[]
            for pair in r['score'][:16]:
                scores=[sum(q) for q in zip(*pair)]
                mem.append(scores.index(max(scores)))
            assert data['memories'][j]==mem
            for s,a,b in [(1,0,0),(3,0,1),(5,1,0),(15,1,1)]:
                gold=[a*b,a,b,1,a|b,int(a==b),int(a<=b),int(a>=b)][j]
                assert mem[s]==gold^int(s==1)
        for f,bad in enumerate([set(),{1},{2},{3},{1,2}]):
            for d in range(2):
                name=f'{seed}/{f}/{d}'
                methods={m:dict(correct=0,wrong=0,skip=0,late=0,old=0) for m in names}
                flags=dict(novel=0,conflict=0,split=0,empty=0)
                known=unseen=errors=True
                for n,episode in enumerate(fit['streams']):
                    for j,mem in enumerate(data['memories']):
                        path=f'{n}/{j}/{f}/{d}'
                        events=data['rows'][path]
                        measured=rows[seed+'/'+path]
                        assert len(events)==len(measured)==25
                        direct={}
                        flips=[]
                        wrong=[]
                        for i,s in enumerate(episode['source']):
                            pair=None
                            if s in (3,5) and len(flips)<3:
                                flips.append(len(flips)+1 in bad)
                                pair=8-s if flips[-1] else s
                            assert len(flips)<=3
                            hit=flips.count(False)
                            miss=flips.count(True)
                            def take(a,b):
                                if not s:
                                    return None
                                other=8-s if s in (3,5) else s
                                vals=([mem[s]] if a else [])+([mem[other]] if b else [])
                                return vals[0] if vals and min(vals)==max(vals) else None
                            raw=take(miss<=1,hit<=1)
                            first=take(True not in flips[:1],False not in flips[:1])
                            preds=dict(robust=direct.get(s,raw),local=direct.get(s),frozen=raw,
                                 strict=direct.get(s,take(not miss,not hit)),first=direct.get(s,first),
                                 none=direct.get(s,take(True,True)))
                            target=(n+j)%2 if s==0 else mem[s]^int(s==3 and d and i>=10)
                            reply=target if i//5==2 and s in (0,3) else None
                            if reply is not None:
                                direct[s]=reply
                            item=dict(actions=preds,novel=s==0,split=s!=0 and raw is None,empty=False,
                                      conflict=min(hit,miss)>0,pair=pair,reply=reply)
                            assert events[i]==item and measured[i]==dict(s=s,want=target,asked=len(flips),**item)
                            for k in flags:
                                flags[k]+=int(item[k])
                            for m,v in preds.items():
                                z=methods[m]
                                z['skip']+=int(v is None)
                                z['correct']+=int(v==target)
                                z['wrong']+=int(v is not None and v!=target)
                                z['late']+=int(i>14 and v!=target)
                                z['old']+=int(i>14 and s in (1,5,15) and v!=target)
                            a=preds['robust']
                            if a is None and s and len(flips)==3:
                                known=False
                            if s==0 and i<15 and a is not None:
                                unseen=False
                            if a is not None and a!=target:
                                wrong.append(i)
                        assert len(flips)==3
                        if wrong and not (d and wrong==[episode['source'].index(3,10)]):
                            errors=False
                groups[name]=dict(methods=methods,flags=flags)
                if f<4:
                    checks[name+'/known']=known
                    checks[name+'/unseen']=unseen
                    checks[name+'/errors']=errors
                    checks[name+'/late']=methods['robust']['late']==0
        def wins(m):
            return sum(g['methods'][m]['correct'] for k,g in groups.items() if k.startswith(seed+'/') and k.split('/')[1] in ('1','2','3'))
        checks[seed+'/gain']=all(wins('robust')>wins(m) for m in ('none','strict','first'))
    assert report==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Checked every online decision, contradiction and personal update.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
