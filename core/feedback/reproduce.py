"""Run the frozen comparison, optionally retraining independently before evaluation."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import argparse,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from shift1134 import CONDITIONS,RETURN,run,report
from recurrent1133 import fit


def reproduce(folder,i,train=False):
    w=json.loads((folder/f'weights{i}.json').read_bytes())
    bank={arm:{k:np.array(v) for k,v in values.items()} for arm,values in w.items()}
    if train:
        other,_=fit(i,lambda:None)
        for arm in bank:
            for key,v in bank[arm].items():np.testing.assert_allclose(other[arm][key],v,atol=1e-8,rtol=1e-8)
        bank=other
    traces,obs=run(i,bank)
    return report(i,traces,obs)


def main():
    if not __debug__:raise SystemExit('Enable assertions')
    cli=argparse.ArgumentParser();cli.add_argument('--train',action='store_true');args=cli.parse_args()
    folder=Path(__file__).resolve().parent
    rows=[reproduce(folder,i,args.train) for i in range(3)]
    expected=json.loads((folder/'report.json').read_bytes())
    assert rows==expected,'result differs from published run'
    for g in RETURN:
        for c in CONDITIONS:
            s=[row['groups'][g][c]['arms'] for row in rows]
            print(g,c,*[f"{k}={np.mean([v[k]['late'] for v in s]):.2%}" for k in ('net','linear','filter')])
    print('Matched all recorded comparisons. Research criteria met:',all(x['passed'] for x in rows))


if __name__=='__main__':main()
