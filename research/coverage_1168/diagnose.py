"""Post-hoc attribution of wrong answers before and after the first relevant measurement."""
import gzip
import json
import sys
from pathlib import Path


def diagnose(path):
    report=json.loads((path/'report.json').read_bytes())
    totals={}
    with gzip.open(path/'events.jsonl.gz','rt') as stream:
        for line in stream:
            world,traces=json.loads(line)
            cut=world['cut']
            for key,rows in traces.items():
                branch,method=key.split('/')
                if branch not in ('split','unanimous'):continue
                kind=int(branch=='split')
                data=totals.setdefault(key,dict.fromkeys(['unseen','both_before','first_wrong','first_no_switch',
                      'first_needs_switch','never_changed','before','after','other','changed_back'],0))
                def flip(t,j):
                    return int(len(set(world['votes'][t][j]))>1)==kind
                arrivals=[t+3 for t in range(cut,cut+7) if flip(t,rows[t][0])]
                first=arrivals[0] if arrivals else cut+10
                if not arrivals:data['unseen']+=1
                else:
                    t=first-3
                    q=rows[t][0]
                    major=sorted(world['votes'][t][q])[1]
                    value=world['truth'][branch][t][q]
                    before=rows[first-1][1][kind]
                    # Measure a sign crossing against the previous belief, not hidden regime accuracy.
                    if (before>=2)!=(major==value):
                        data['first_needs_switch']+=1
                        data['first_no_switch']+=int((rows[first][1][kind]>=2)==(before>=2))
                        signs=[rows[u][1][kind]>=2 for u in range(first,cut+10)]
                        data['never_changed']+=int(all(v==(before>=2) for v in signs))
                        data['changed_back']+=int(any(v!=(before>=2) for v in signs) and signs[-1]==(before>=2))
                    preferred=(world['reverse'] if kind else False)
                    data['first_wrong']+=int((major==value)!=preferred)
                for t in range(cut+3,cut+10):
                    for j,answer in enumerate(rows[t][2]):
                        if answer!=world['truth'][branch][t][j]:
                            group='other' if not flip(t,j) else 'before' if t<first else 'after'
                            data[group]+=1
                        if flip(t,j) and t<first:
                            assert answer==traces['keep/'+method][t][2][j]
                            data['both_before']+=1
    for key,a in totals.items():
        assert a['unseen']==report['totals'][key][6]
        assert a['before']+a['after']+a['other']==report['totals'][key][0]
    return totals


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    print(json.dumps(diagnose(Path(sys.argv[1])),sort_keys=True,indent=2))
