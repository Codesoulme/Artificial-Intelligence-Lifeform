"""Read-only checks of the timing and consequences of renewed paired evidence."""
import gzip,json,random,argparse
from pathlib import Path


def compare(root):
    audit=json.loads((root/'audit.json').read_bytes());output={}
    fields=audit['fields'];method=audit['methods'].index('full')
    for group in ('base','relations','new','extra','cross','renew'):
        for arm,block in json.loads(gzip.decompress((root/(group+'.json.gz')).read_bytes())).items():
            steps=[[0,0.,0,0.] for _ in range(16)]
            for trajectory,forecast in zip(block['log']['full'],block['prob'],strict=True):
                for t,((k,w,pause,left,right),joint) in enumerate(zip(trajectory,forecast,strict=True)):
                    assert abs(sum(joint)-10**9)<=2 and min(joint)>=0
                    for i,bit in enumerate((1,2)):
                        if k&bit:continue
                        seen=(right,left)[i]
                        if w:assert seen in (0,1)
                        keep=[(j,m) for j,m in enumerate(joint) if not w or ((j>>i)&1)==seen]
                        den=sum(m for j,m in keep)
                        p=sum(m for j,m in keep if (j>>(1-i))&1)/den
                        assert abs(p-.25)<1e-6 or bool(pause&bit)==(p>.25)
                        col=2 if pause&bit else 0
                        steps[t][col]+=1;steps[t][col+1]+=p
            report=[]
            for (answered,pred,paused,hidden),scores in zip(steps,audit['steps'][arm][method],strict=True):
                counts=dict(zip(fields,scores,strict=True));wrong=counts['wrong']
                assert answered==wrong+counts['continuedCorrect'] and paused==counts['pause']
                report.append([answered,pred,wrong,paused,hidden,counts['missed']-wrong])
            output[arm]=report
    assert set(output)==set(audit['totals'])
    return output


def aggregate(report,arms,start=0,end=16):
    return [sum(col) for col in zip(*(s for k in arms for s in report[k][start:end]),strict=True)]


def risk_by_phase(root):
    audit=json.loads((root/'audit.json').read_bytes());events=audit['events']
    index=audit['methods'].index('full');result={}
    for group in ('relations','renew'):
        data=json.loads(gzip.decompress((root/(group+'.json.gz')).read_bytes()))
        for arm,block in data.items():
            if arm not in events:continue
            e=events[arm];totals=[[0,0.,row[index][5]] for row in e['parts']]
            for log,probs,start,first in zip(block['log']['full'],block['prob'],e['start'],e['first'][index],strict=True):
                for t,((k,w,pause,left,right),prob) in enumerate(zip(log,probs,strict=True)):
                    part=0 if t<start else 1 if t<first else 2 if t==first else 3
                    a,b,c,d=prob
                    p=[(c+d)/sum(prob),(b+d)/sum(prob)]
                    if w and k==1:p[1]=d/(c+d) if left else b/(a+b)
                    if w and k==2:p[0]=d/(b+d) if right else c/(a+c)
                    for bit,v in zip((1,2),p):
                        if not ((k|pause)&bit):
                            assert v<=.250001
                            totals[part][0]+=1;totals[part][1]+=v
            assert all(n==wrong+row[index][-1] for (n,_,wrong),row in zip(totals,e['parts']))
            result[arm]=totals
    return result


def examine(root):
    audit=json.loads((root/'audit.json').read_bytes());events=audit['events'];output={}
    for group in ('relations','renew'):
        data=json.loads(gzip.decompress((root/(group+'.json.gz')).read_bytes()))
        for arm,record in data.items():
            if arm not in events:continue
            e=events[arm];output[arm]={}
            for index,m in enumerate(audit['methods']):
                table=[[0]*8 for _ in range(4)];gaps=[];during=0
                for seed,log,start,first in zip(audit['seeds'],record['log'][m],e['start'],e['first'][index],strict=True):
                    assert start==(8 if arm=='switch' else random.Random(seed+23000000).randrange(4,12))
                    observed=next((t for t in range(start,16) if log[t][0]==3),16)
                    assert observed==first
                    if first<16:gaps.append(first-start)
                    if first<start+2:during+=1
                    for t,(k,wait,mask,left,right) in enumerate(log):
                        assert (left>=0)==bool(k&1) and (right>=0)==bool(k&2)
                        part=0 if t<start else 1 if t<first else 2 if t==first else 3
                        row=table[part];n=k.bit_count();paused=mask.bit_count()
                        for j,v in enumerate([1,n,sum(y==1 for y in (left,right)),paused,wait,int(n==2),int(n==0),2-n-paused]):row[j]+=v
                for j,row in enumerate(table):
                    steps,checks,true,missed,pause,wrong,wait,cost,double,skip,correct=e['parts'][j][index]
                    assert row==[steps,checks,true,pause,wait,double,skip,correct+wrong]
                    assert cost==100*wrong+25*pause+wait and wrong<=missed
                assert len(gaps)==table[2][0]
                output[arm][m]=dict(observed=len(gaps),firstTwo=during,totalDelay=sum(gaps),
                                     exposedSteps=table[1][0],decisions=table[1][7])
    assert set(output)==set(events)
    return output


def combine(stats,arms,method):
    return {k:sum(stats[arm][method][k] for arm in arms) for k in stats[arms[0]][method]}


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser();parser.add_argument('--results',type=Path,default=Path(__file__).resolve().parent/'results')
    root=parser.parse_args().results;stats=examine(root)
    for key in stats['change']:
        print(key,combine(stats,['change','brief','noiseChange','noiseBrief'],key))

    report=compare(root)
    print('scope answers expected_errors errors pauses expected_misses_in_pauses misses_in_pauses')
    print('all',*aggregate(report,report))
    print('after-switch',*aggregate(report,['switch'],8))

    for arm,values in risk_by_phase(root).items():print(arm,values)
