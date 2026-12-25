"""Cost identity on the same inspection schedule, separating the last receipt from earlier history."""
import json, sys
from pathlib import Path
import numpy as np


def decompose(root):
    report=json.loads((root/'audit.json').read_bytes())
    assert not report['pilot']
    single=json.loads((root/'onestep.json').read_bytes())
    indices=np.random.default_rng(118601).integers(0,128,(5000,128))
    results={}
    for arm,by in report['scores'].items():
        if (root/'STOP').exists() or (Path(__file__).parent/'STOP').exists():raise SystemExit('STOP')
        results[arm]={}
        for col,name in enumerate(('all','late','recovery')):
            actual=np.asarray(by['full_choose'])[:,col]
            neutral=np.asarray(by['expected_replay'])[:,col]
            last=np.asarray(single[arm][name+'_all']['per_world'])
            assert actual.shape==neutral.shape==last.shape==(128,)
            hybrid=actual-last
            prior=hybrid-neutral
            total=actual-neutral
            assert total.sum()==report['tests'][arm]['expected_replay'][name]['delta']
            assert last.sum()==single[arm][name+'_all']['cost_delta']
            assert np.array_equal(total,last+prior)
            start,stop=report['windows'][name]
            assert np.all((hybrid>=0)&(hybrid<=stop-start))
            stats=dict(real=float(actual.sum()),hybrid=float(hybrid.sum()),neutral=float(neutral.sum()),
                       last=float(last.sum()),earlier=float(prior.sum()),combined=float(total.sum()),
                       earlier_ci=np.quantile(prior[indices].mean(1),[.025,.975]).tolist(),
                       earlier_per_world=prior.tolist())
            results[arm][name]=stats
            print(arm,name,stats['combined'],stats['last'],stats['earlier'],stats['earlier_ci'])
    return results


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    root=Path(sys.argv[1])
    x=decompose(root)
    path=root/'history.json'
    if path.exists():assert json.loads(path.read_bytes())==x
    else:
        with path.open('x',encoding='utf8',newline='\n') as f:
            json.dump(x,f,sort_keys=True,indent=2,allow_nan=False)
            f.write('\n')
