"""Descriptive payoff accounting. No alternative is fitted or chosen on these results."""
import sys,gzip,json
from pathlib import Path
out=Path(sys.argv[1])
log=json.loads(gzip.decompress((out/'events.json.gz').read_bytes()))
assert len(log)==128
fields='n waits changes better worse expected gross net delta refused_better refused_worse wrong_before wrong_after paused_before paused_after'.split()
report={}
for seed,arms in log.items():
    if (out/'STOP').exists():raise SystemExit('STOP')
    for arm,data in arms.items():
        for schedule,trace in data['traces'].items():
            key=arm+'_'+schedule
            groups=report.setdefault(key,{})
            for t,((pair,tie,labels),(q,y,acts,waits)) in enumerate(zip(data['rows'],trace,strict=True)):
                j=q['j']
                truth=labels[1-j]
                assert y==labels[j] and acts[6]==int(q['direct']>0)
                default=25 if acts[6] else 100*truth
                raw=25 if acts[0] else 100*truth
                conditional=25 if acts[8] else 100*truth
                wait=waits[0]
                possible=(default-conditional) if q['eligible'] else 0
                assert raw==(conditional if wait else default)
                delta=raw+q['price']*wait-default
                values=[1,wait,int(raw!=default),int(raw<default),int(raw>default),q['score'] if q['eligible'] else 0.,
                        possible,possible-int(q['eligible'])*q['price'],delta,int(not wait and possible>0),
                        int(not wait and possible<0),truth*(1-acts[6]),truth*(1-acts[0]),acts[6],acts[0]]
                # Factor the refitted joint predictor into a default action and an optional update.
                # Evaluate all eight combinations of original/refit default, wait decision, conditional action.
                fee=q['price']
                ref=q['refit']
                assert waits[4]==int(ref[3]>fee/100)
                assert waits[5]==int(q['gain']>fee/100)
                costs=groups.setdefault('hybrids',[0]*8)
                for mask in range(8):
                    do_wait=waits[4 if mask&2 else 5]
                    value=(ref[2][y] if mask&4 else q['conditional'][y]) if do_wait else (ref[1] if mask&1 else q['prior'])
                    costs[mask]+=(25 if value>.25 else 100*truth)+fee*do_wait
                opt=groups.setdefault('refit_after',dict(n=0,wait=0,changed=0,before=0,after=0,paid=0))
                opt['n']+=1
                opt['wait']+=waits[4]
                opt['changed']+=int((ref[1]>.25)!=acts[4])
                opt['before']+=25 if ref[1]>.25 else 100*truth
                opt['after']+=25 if acts[4] else 100*truth
                opt['paid']+=(25 if acts[4] else 100*truth)+fee*waits[4]
                # Decompose the T1189 comparison under exactly the same questions and feedback.
                v0=25 if q['prior']>.25 else 100*truth
                v1=25 if q['conditional'][y]>.25 else 100*truth
                old_cost=(v1+fee) if waits[5] else v0
                switch_default=(v1+fee) if waits[5] else default
                switch_wait=(v1+fee) if wait else v0
                now=raw+fee*wait
                assert old_cost==(25 if acts[5] else 100*truth)+fee*waits[5]
                changes=[1,now-old_cost,switch_default-old_cost,now-switch_default,
                         switch_wait-old_cost,now-switch_wait,default-v0,v1-default,v1-v0]
                mode='both' if wait and waits[5] else 'new' if wait else 'old' if waits[5] else 'neither'
                parts=groups.setdefault('decomposition',{})
                for group in [mode,'total','crossing' if q['eligible'] else 'same']:
                    dest=parts.setdefault(group,[0]*len(changes))
                    for i,val in enumerate(changes):dest[i]+=val
                labels0=['all','wait' if wait else 'declined' if q['eligible'] else 'ineligible']
                if q['eligible']:
                    labels0.append('positive' if q['conditional'][1]>q['conditional'][0] else 'negative')
                    labels0.append('nonpositive' if q['score']<=0 else 'low' if q['score']<=.01 else
                                   'medium' if q['score']<=.05 else 'large')
                    labels0.append('elig_stop' if acts[6] else 'elig_keep')
                if waits[0]!=waits[1]:labels0.append('added' if wait else 'removed')
                if t<8:labels0.append('early')
                else:labels0.append('late')
                if t>=11:labels0.append('recovery')
                if t==11:labels0.append('step12')
                if arm=='delay':
                    base=arms['return']['traces'][schedule][t]
                    labels0.append('ask_same' if j==base[0]['j'] else 'ask_changed')
                for label in labels0:
                    record=groups.setdefault(label,dict.fromkeys(fields,0))
                    for field,value in zip(fields,values,strict=True):record[field]+=value
                if raw!=default or (not wait and possible>0):
                    examples=groups.setdefault('examples',{})
                    tag='improved' if raw<default else 'harmed' if raw>default else 'missed'
                    examples.setdefault(tag,dict(seed=int(seed),step=t+1,receipt=y,actual=truth,
                        default=acts[6],conditional=acts[8],estimate=q['score'],net=possible-q['price']))
for key,groups in report.items():
    parts=groups['decomposition']
    for mode in ('both','old','new','neither','crossing','same'):
        parts.setdefault(mode,[0]*9)
    for v in parts.values():assert v[1]==v[2]+v[3]==v[4]+v[5]
    assert parts['total'][0]==2048 and parts['both'][1]==0
    for i,total in enumerate(parts['total']):
        assert total==sum(parts[m][i] for m in ('both','old','new','neither'))
        assert total==parts['crossing'][i]+parts['same'][i]
    for label in ('positive','negative','wait','declined','ineligible','added','removed','ask_same','ask_changed',
                  'nonpositive','low','medium','large','elig_stop','elig_keep'):
        groups.setdefault(label,dict.fromkeys(fields,0))
    for k in ('n','waits','delta','net','gross'):
        base=groups['all'][k]-groups['ineligible'][k]
        assert base==sum(groups[z][k] for z in ('positive','negative'))
        assert base==sum(groups[z][k] for z in ('nonpositive','low','medium','large'))
        assert base==groups['wait'][k]+groups['declined'][k]
    assert groups['all']['n']==2048 and groups['wait']['net']==-groups['all']['delta']
with (out/'diagnose.json').open('x',encoding='utf8',newline='\n') as f:
    json.dump(report,f,sort_keys=True,indent=2,allow_nan=False)
    f.write('\n')
print({k:v['all']['waits'] for k,v in report.items()},flush=True)
