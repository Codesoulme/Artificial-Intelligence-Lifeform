"""Post-plan paired diagnosis. Group by divergent *observed* replies before acting."""
import gzip, json, sys
from pathlib import Path

out = Path(sys.argv[1])
log = json.loads(gzip.decompress((out/'events.json.gz').read_bytes()))
assert len(log)==128
methods = {'direct':0,'matched':1,'short':2,'dual':4,'slow':7,'pause':9}
fields = ('n','opposite','separate_oracle','shared_oracle','both_keep','both_pause','different',
          'right_direction','return_cost','swap_cost','pair_cost','both_boundary')
result = {}
for schedule in ('choose','fixed'):
    splits = {}
    examples = {}
    people = {}
    for seed,arms in log.items():
        if (out/'STOP').exists():
            raise SystemExit('STOP')
        first = None
        seen = set()
        for t in range(16):
            left, right = [arms[a]['traces'][schedule][t] for a in ('return','swap')]
            row1,row2 = [arms[a]['rows'][t] for a in ('return','swap')]
            assert row1[:2]==row2[:2]
            if first is None:
                assert left[:1]+left[2:]==right[:1]+right[2:]
            if t<11:
                assert row1==row2 and left==right
                continue
            j1,j2 = left[0],right[0]
            q1,q2 = row1[0][1-j1],row2[0][1-j2]
            y1,y2 = row1[2][1-j1],row2[2][1-j2]
            if first is None:
                group = 'same_prefix'
            elif j1!=j2:
                group = 'different_question'
            elif q1 in seen:
                group = 'direct_evidence'
            else:
                group = 'other_evidence'
            if schedule=='fixed':
                assert j1==j2
            if first is None:
                assert j1==j2
            if group not in splits:
                splits[group] = {m:dict.fromkeys(fields,0) for m in methods}
            same_edge = int(all(r[4][3]==.25 and r[4][2]>.25 for r in (left,right)))
            for m,i in methods.items():
                a,b = left[5][i],right[5][i]
                u,v = (.25 if a else y1),(.25 if b else y2)
                separate = .25*(y1+y2)
                shared = min(.5,y1+y2)
                if first is None:
                    assert a==b and u+v>=shared
                values = [1,int(y1!=y2),separate,shared,int(a==b==0),int(a==b==1),int(a!=b),
                          int(a!=b and a==y1 and b==y2),u,v,u+v,same_edge]
                for key,value in zip(fields,values,strict=True):
                    splits[group][m][key] += value
                if m=='direct' and y1!=y2 and (a!=y1 or b!=y2):
                    examples.setdefault(group,dict(seed=seed,step=t+1,prior_difference=first,
                        sources=[q1,q2],labels=[y1,y2],actions=[a,b],scores=[left[3][0],right[3][0]]))
            if left[1]!=right[1] and first is None:
                first=t+1
            if j1==j2 and left[1]!=right[1]:
                seen.add(row1[0][j1])
        people[seed] = first
    assert sum(row['direct']['n'] for row in splits.values())==640
    result[schedule] = dict(groups=splits,first_divergent_receipt=people,examples=examples)
# Post-result only. Group by the simulator's hidden source role, never by an input to the learner.
import random
roles = ['high_stays','high_falls','low_rises','low_stays']
result['partial'] = {}
for schedule in ('choose','fixed'):
    groups = {g:{m:dict(n=0,wrong=0,paused=0,cost=0,missed=0) for m in methods}
              for g in ['before',*roles]}
    for seed,arms in log.items():
        order = random.Random(int(seed)).sample(range(4),4)
        for t,(row,action) in enumerate(zip(arms['partial']['rows'],arms['partial']['traces'][schedule],strict=True)):
            j = 1-action[0]
            s = row[0][j]
            group = 'before' if t<8 else roles[order.index(s)]
            y = row[2][j]
            for m,i in methods.items():
                stop = action[5][i]
                z = groups[group][m]
                z['n'] += 1
                z['missed'] += y
                z['paused'] += stop
                z['wrong'] += (1-stop)*y
                z['cost'] += .25*stop+(1-stop)*y
    assert sum(group['direct']['n'] for group in groups.values())==2048
    result['partial'][schedule] = groups
with (out/'diagnose.json').open('x',encoding='utf8',newline='\n') as f:
    json.dump(result,f,sort_keys=True,indent=2,allow_nan=False)
    f.write('\n')
print({s:{g:v['direct']['n'] for g,v in x['groups'].items()} for s,x in result.items() if s!='partial'})
