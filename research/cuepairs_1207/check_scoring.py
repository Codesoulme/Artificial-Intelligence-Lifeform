"""Constructed scoring controls, never passed to training or counted as model results."""
import evaluate as e


def mock(c,kind):
    output=[]
    for i in range(16):
        x,z=16+i//4,24+i%4;supports=[[x,z^2,c],[x^2,z,c]]
        if c==35:supports.reverse()
        for y in range(4):
            other=(y+1)%4
            r,u=dict(correct=(y,other),inverse=(other,y),copy=(y,y),ignore=(0,0))[kind]
            output.append(dict(query=[x,z,c],supports=supports,same=y,related=r,other=u,receipt=y,frozen=0))
    return output


def check():
    for seed in e.SEEDS:
        seen={tuple(a[1]) for a,b,o in e.plans(seed)['ordinary']};tests={}
        for kind in ('correct','inverse','copy','ignore'):
            a,b=[mock(c,kind) for c in (34,35)]
            test=e.group(a,b,seen);test.update(cases=a,damage=0,comparisons={});tests[kind]=test
            for name,n in [('held',48),('trained',16)]:
                v=test[name];assert v['joint']==n*(kind=='correct') and v['wrong']==n*(kind=='inverse')
                assert v['mismatch']==n*(kind=='inverse') and v['frozen']==0
                assert v['related']-v['repeat']=={'correct':n,'inverse':-n,'copy':0,'ignore':0}[kind]
        focus=tests['correct'];focus['comparisons']={k:e.compare(focus,tests[k]) for k in ('copy','ignore')}
        assert all(e.criteria(focus,0,12).values()) and not e.criteria(focus,0,11)['both']
        for key in ('copy','ignore','inverse'):assert not e.criteria(tests[key],0,0)['transfer']
        focus['damage']=51;assert e.criteria(focus,0,12)['online'];focus['damage']=52;assert not e.criteria(focus,0,12)['online']
        focus['held']['joint']=24;focus['held']['mismatch']=57;assert e.criteria(focus,0,12)['mismatch']
        focus['held']['mismatch']=58;assert not e.criteria(focus,0,12)['mismatch']
    print('Scoring checks passed on both training layouts.')


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    check()
