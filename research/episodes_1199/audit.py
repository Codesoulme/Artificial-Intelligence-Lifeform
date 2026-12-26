"""Verify published T1199 evidence or compare an independent replay, without running SPORA."""
import argparse
import hashlib
import json
from pathlib import Path

from answers import inspect
from score import read, score

HERE = Path(__file__).resolve().parent
STORE = HERE/'results'


def check(root):
    for rel, expected in read(STORE/'sources.json').items():
        file = HERE.parents[1]/rel
        if not file.is_file() and rel.startswith('core/'):
            file = HERE.parents[1]/'github_core'/rel
        raw = file.read_bytes().replace(b'\r\n', b'\n')
        assert hashlib.sha256(raw).hexdigest() == expected, rel
    expected = read(STORE/'score.json')
    assert json.loads(json.dumps(score(root), allow_nan=False)) == expected, 'score mismatch'
    diagnostics = [inspect(root, batch) for batch in range(2)]
    assert diagnostics == read(STORE/'changes.json'), 'change counts differ'
    if root.resolve() != STORE.resolve():
        for batch in range(2):
            names = [f'b{batch}-{mode}-{end}/train.json' for mode in ('single', 'multi')
                     for end in (24, 48, 72, 96)]
            names += [f'b{batch}-world-{i}/trace.json.gz' for i in range(8)]
            for name in names:
                actual, stored = (base/name for base in (root, STORE))
                sample, ref = actual.read_bytes(), stored.read_bytes()
                if name.endswith('.json'):
                    # A Windows Git checkout may translate LF into CRLF.
                    sample, ref = (v.replace(b'\r\n', b'\n') for v in (sample, ref))
                assert sample == ref, name
        print('Replay matches all 16 training records and 16 compressed traces (excluding timings).')
    print('Source hashes, scores and paired changes verified.')
    for batch, report in enumerate(expected):
        print(f'Batch {batch}: correct after eight examples, out of 128')
        print({key: rec['correct'][-1] for key, rec in report['summary'].items()})
        print('Criteria:', report['passed'])
        for pair in ('fast-frozen', 'joint-off', 'shift-fast'):
            last = diagnostics[batch]['changes'][pair][-1]
            print(pair, {k: last[k] for k in ('changed', 'fix', 'break', 'wrongToWrong')})


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path, nargs='?', default=STORE)
    check(cli.parse_args().root)
