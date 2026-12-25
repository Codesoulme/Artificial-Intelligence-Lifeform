"""Descriptive checks only. No refitting, threshold selection or model changes."""
import gzip, json, sys
from pathlib import Path

out=Path(sys.argv[1])
log=json.loads(gzip.decompress((out/'events.json.gz').read_bytes()))
assert len(log)==128
fields=('n','truth','pred','wait','change','benefit','harm','expected','actual','before','select','always',
        'brier_prior','brier_post','brier_used','wrong_before','wrong_select','pause_before','pause_select')
report={}
for seed,arms in log.items():
    if (out/'STOP').exists():
        raise SystemExit('STOP')
    for arm,data in arms.items():
        for schedule,trace in data['traces'].items():
            key=arm+'_'+schedule
            groups=report.setdefault(key,{})
            for t,((pair,tie,labels),(q,y,other,acts)) in enumerate(zip(data['rows'],trace,strict=True)):
                assert y==labels[q['j']]
                true=labels[1-q['j']]
                pre=q['prior']
                post=q['conditional'][y]
                used=post if q['wait'] else pre
                assert acts[0]==int(used>.25) and acts[1]==int(pre>.25)
                before=25 if acts[1] else 100*true
                raw=25 if acts[0] else 100*true
                always=25 if acts[2] else 100*true
                expected=q['gain']
                waited=int(q['wait'])
                values=[1,true,pre,waited,int(acts[0]!=acts[1]),int(raw<before),int(raw>before),
                        expected,(before-always)/100,before,raw+waited,always+1,(pre-true)**2,(post-true)**2,
                        (used-true)**2,(1-acts[1])*true,(1-acts[0])*true,acts[1],acts[0]]
                labels0=['all', 'wait' if waited else 'skip', 'prior_stop' if acts[1] else 'prior_keep',
                         'same_action' if (q['conditional'][0]>.25)==(q['conditional'][1]>.25) else
                         'small' if expected<=.01 else 'medium' if expected<=.03 else 'large']
                if waited:
                    labels0.append('positive' if q['conditional'][1]>q['conditional'][0] else 'negative')
                if t>=8:labels0.append('late')
                if t>=11:labels0.append('recovery')
                if t>=(10 if arm=='long' else 11):labels0.append('end')
                if t==11:labels0.append('step12')
                if t>=12:labels0.append('last4')
                for label in labels0:
                    record=groups.setdefault(label,dict.fromkeys(fields,0))
                    for field,value in zip(fields,values,strict=True):record[field]+=value
                if raw!=before:
                    examples=groups.setdefault('examples',{})
                    tag='improved' if raw<before else 'harmed'
                    examples.setdefault(tag,dict(seed=int(seed),step=t+1,pair=pair,receipt=y,actual=true,
                        prior=pre,post=post,expected=expected,asked=q['j'],cost_change=(raw+waited-before)/100))
for key,groups in report.items():
    for label in ('same_action','small','medium','large','wait','skip','positive','negative'):
        groups.setdefault(label,dict.fromkeys(fields,0))
    for field in ('n','wait','select','before','always'):
        assert sum(groups[label][field] for label in ('same_action','small','medium','large'))==groups['all'][field]
        assert groups['positive'][field]+groups['negative'][field]==groups['wait'][field]
    assert groups['all']['n']==2048
    assert groups['wait']['select']==groups['all']['select']-groups['skip']['before']
with (out/'diagnose.json').open('x',encoding='utf8',newline='\n') as f:
    json.dump(report,f,sort_keys=True,indent=2,allow_nan=False)
    f.write('\n')
print({k:v['all']['wait'] for k,v in report.items()},flush=True)
