"""Verify the mixed-training follow-up with frozen parameters or a fresh fit."""
from reproduce import np, json, Path, argparse
from mix1135 import evaluate, train, CASES, FEEDBACK, ARMS


def rerun(folder, i, retrain=False):
    def read(name):
        return json.loads((folder/name).read_bytes())
    old = read(f'weights{i}.json')
    mixed = read(f'mixed_weights{i}.json')
    params = {**mixed, 'old':old['net'], 'linear_old':old['linear']}
    bank = {a:{k:np.asarray(v) for k,v in p.items()} for a,p in params.items()}
    if retrain:
        again, _, _ = train(i)
        for arm, p in again.items():
            for k,v in p.items():
                np.testing.assert_allclose(v, bank[arm][k], atol=1e-8, rtol=1e-8)
        bank.update(again)
    return evaluate(i,bank)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    cli=argparse.ArgumentParser()
    cli.add_argument('--train', action='store_true')
    folder=Path(__file__).resolve().parent
    args=cli.parse_args()
    rows=[rerun(folder,i,args.train) for i in range(3)]
    assert rows == json.loads((folder/'mixed_report.json').read_bytes())
    for g in FEEDBACK:
        for case in CASES:
            data=[r['groups'][g][case]['arms'] for r in rows]
            print(g,case,*[f"{arm}={np.mean([v[arm]['late'] for v in data]):.2%}" for arm in ARMS])
    print('Matched all recorded comparisons. Research criteria met:',all(x['passed'] for x in rows))
