"""Post-hoc reliability of the already published predictions. No fitting or label regeneration."""
import argparse,gzip,json
from pathlib import Path


def compare(root):
    audit=json.loads((root/'audit.json').read_bytes());output={}
    fields=audit['fields'];method=audit['methods'].index('full')
    for group in ('base','relations','new','extra','cross'):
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


def reversal(root):
    # Only the evaluator uses the known opposite relation, after the decisions.
    # For a skipped pair exactly one item is true, but its side is unknown here.
    block=json.loads(gzip.decompress((root/'relations.json.gz').read_bytes()))['switch']
    result={}
    for name in ('full','current','noWait','cautious','previousNet'):
        bins=[[0]*8 for _ in range(3)];zero=0
        for trajectory in block['log'][name]:
            evidence=0
            for k,wait,mask,left,right in trajectory[8:]:
                row=bins[min(evidence,2)];row[0]+=1
                if k==3:
                    assert left+right==1
                    row[1]+=1;evidence+=1
                elif k==0:
                    row[2]+=1;row[3]+=2-mask.bit_count()
                elif mask==0:
                    bad=1-max(left,right);row[4]+=1;row[5]+=bad
                    row[6]+=wait;row[7]+=wait*bad
            zero+=int(evidence==0)
        result[name]=dict(noDouble=zero,bins=bins)
    return result


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser();cli.add_argument('--results',type=Path,default=Path(__file__).resolve().parent/'results')
    root=cli.parse_args().results;report=compare(root)
    print('arm answered expected_errors actual_errors paused expected_missed_paused actual_missed_paused')
    for arm in report:print(arm,*aggregate(report,[arm]))
    print('all',*aggregate(report,report))
    for arm in ('switch','iid','commonSwap','opposite'):
        for t in (0,8):print(arm,t,*aggregate(report,[arm],t,t+8))
    print('reversal',reversal(root))
