"""Reconstruct interventions, score differences and source membership."""
from pathlib import Path
import sys
from train import ROOT,read


def compare(step,base,index,wanted):
    reading=step['reads'][index]
    reference=base['reads'][index]
    known=len(wanted)
    largest=[0.,0.]
    changes=[0,0]
    failures=0
    def best(components):
        a,b=components
        return max(range(4),key=lambda k:a[k]+b[k])
    for j in range(8):
        x=reading['score'][j]
        y=reference['score'][j]
        side=int(j>=known)
        changes[side]+=int(best(x)!=best(y))
        distance=max(abs(a-b) for u,v in zip(x,y) for a,b in zip(u,v))
        largest[side]=max(largest[side],distance)
        if j<known:
            failures+=int(best(x)!=wanted[j])
            c=reading['coverage'][j]
            failures+=int(sum(c)<=.99*len(c))
    failures+=int([best(x) for x in reading['score'][:known]]!=reading['reverse'][:known] or
                  max(reading['coverGap'],reading['scoreGap'])>1e-6)
    if 'stats' in step:
        assert set(step['stats'][index])=={'m2.','m4.'}
        for r in step['stats'][index].values():
            failures+=int(r['rank']!=known or max(r['current'],r['spill'])>1e-6)
    return dict(faults=failures,known=largest[0],unseen=largest[1],flips=changes[0],other=changes[1],
                equal=int(step['after'][index]==base['after'][index]))


def audit(root):
    names=['F1','F2','U1','U2']
    src=ROOT.parent/'retest_1364/results'
    lessons=read(src/'fit.json')
    rows=read(root/'decisions.json.gz')
    swaps={'all':names,'none':[]}
    for name in names:
        swaps[name]=[name]
        swaps['except'+name]=[x for x in names if x!=name]
    assert read(root/'fit.json')==dict(lessons=lessons,swaps=swaps)
    groups={}
    checks={}
    for seed in ('282000','283000'):
        data=read(root/(seed+'.json.gz'))
        old=read(src/(seed+'.json.gz'))
        assert all(data[k]==old[k] for k in ('first','edits','items','seed','bytes','weights','projection','extra'))
        sizes=data['sizes']
        assert set(sizes)=={site+'.'+group for site in ['m2','m4'] for group in names}
        assert sum(sizes.values())==131072==data['bytes'] and all(v>0 for v in sizes.values())
        assert set(data['trials'])==set(rows[seed])==set(swaps)
        assert data['trials']['all'][1:]==old['control'] and data['trials']['none'][1:]==old['live']
        for method,stage in [('none','edits'),('all','first')]:
            for key in ('reads','after'):
                assert data['trials'][method][0][key]==old[stage][-1][key]
        g={}
        passed=True
        for name,labels in swaps.items():
            trajectory=data['trials'][name]
            assert len(trajectory)==5
            start=trajectory[0]
            saved=0
            for k,amount in sizes.items():
                copied=k[3:] in labels
                if copied:
                    saved+=amount
                assert start['arrays'][k]==data['sources']['base' if copied else 'edited'][k]
            phases=[]
            details=[]
            for i,step in enumerate(trajectory):
                if i:
                    pos,value=[(6,3),(7,2),(6,0),(7,1)][i-1]
                    assert step['before']==trajectory[i-1]['after']
                    assert step['destinations']==[pos]*8 and step['values']==[value]*8
                cases=[]
                for j,lesson in enumerate(lessons[seed]):
                    wanted=lesson['values']+[[],[3],[3,2],[0,2],[0,1]][i]
                    case=compare(step,data['trials']['all'][i],j,wanted)
                    if case['faults'] or case['flips']:
                        passed=False
                    cases.append(case)
                details.append(cases)
                phases.append({k:(max if k in ('known','unseen') else sum)(c[k] for c in cases) for k in cases[0]})
            assert rows[seed][name]==dict(saved=saved,panels=details)
            peak=max(p['known'] for p in phases)
            g[name]=dict(peak=peak,enough=peak<=.0001,phases=phases,saved=saved)
        checks[seed+'/read']=passed
        groups[seed]=g
    selected=[k for k in names if all(g[k]['peak']<=.00001 for g in groups.values())
              and any(not g['except'+k]['enough'] for g in groups.values())]
    checks['unique']=len(selected)==1
    assert read(root/'score.json')==dict(groups=groups,checks=checks,main=selected,keep=all(checks.values()))
    print('Verified swaps and downstream effects.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
