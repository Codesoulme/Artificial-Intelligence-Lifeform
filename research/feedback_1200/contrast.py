"""Post-hoc contrast: change the teaching input while holding feedback and probe fixed."""
from pathlib import Path
import argparse
import json
from measure import read, top


def inspect(root):
    result = {}
    for b in (0,1):
        for train in ('multi','single'):
            for cue in (33,34,35):
                paths = [root/f'b{b}-{train}-96-{cue}-{i}'/'trace.json.gz' for i in (0,8)]
                cases = [c for p in paths for c in read(p)['samples']]
                assert [c['index'] for c in cases] == list(range(16))
                rows = []
                for y in range(4):
                    raw = [c['branches'][y] for c in cases]
                    assert all(v['receipt'] == y for v in raw)
                    answers = [[top(z) for z in row['scores'][:16]] for row in raw]
                    for k, column in enumerate(zip(*answers,strict=True)):
                        p = [v['scores'][k] for v in raw]
                        rows.append(dict(receipt=y, probe=k, answers=column,
                                         types=len(set(column)), scoreTypes=len(set(map(tuple,p)))))
                result[f'b{b}-{train}-{cue}'] = dict(
                    changed=sum(x['types']>1 for x in rows),
                    changedScores=sum(x['scoreTypes']>1 for x in rows),
                    rows=rows)
    return result


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path, nargs='?', default=Path(__file__).resolve().parent/'results')
    print(json.dumps(inspect(cli.parse_args().root), allow_nan=False))
