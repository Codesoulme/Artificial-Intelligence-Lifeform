"""Recompute T1137–T1139 comparisons with the published synthetic weights."""
from reproduce import argparse, json, np, Path
import age1137, agelearn1138, adapt1139

ROOT=Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT/name).read_bytes())


def run(study,train=False):
    results=[]
    for i in range(3):
        mixed=read(f'mixed_weights{i}.json');time=read(f'time_weights{i}.json')
        w=mixed if study==1137 else time
        bank={a:{k:np.array(v) for k,v in q.items()} for a,q in w.items()}
        if study==1137:
            assert age1137.ambiguity()==read('bound_1137.json')
            row,_=age1137.run(i,bank,check=True)
        elif study==1138:
            if train:
                fresh,detail=agelearn1138.train(i)
                for a,p in fresh.items():
                    for k,v in p.items():np.testing.assert_allclose(v,bank[a][k],atol=1e-8,rtol=1e-8)
                bank=fresh
            bank['old']={k:np.array(v) for k,v in mixed['mixed'].items()}
            row=agelearn1138.evaluate(i,bank,check=True)
        else:row=adapt1139.evaluate(i,bank,check=True)
        results.append(row)
    assert results==read(f'report_{study}.json'),study
    count=sum(len(g) for row in results for g in row['groups'].values())
    print(f'T{study} matched {count} seed/condition pairs. Research criteria met: {all(r["passed"] for r in results)}')


if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable assertions')
    cli=argparse.ArgumentParser();cli.add_argument('--study',type=int,choices=(1137,1138,1139));cli.add_argument('--train',action='store_true')
    args=cli.parse_args()
    if args.train and args.study not in (None,1138):cli.error('Only T1138 fits new parameters')
    for number in ([args.study] if args.study else [1137,1138,1139]):run(number,args.train)
