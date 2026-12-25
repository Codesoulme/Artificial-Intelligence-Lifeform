"""Post hoc: rescore only the current majority under fresh faults. Never change the path."""

import gzip
import itertools
import json
import math
import sys
from pathlib import Path
from statistics import fmean


def risk(groups):
    # Three latent group flips followed by the three chosen sources' private flips.
    total = 0.0
    for bits in itertools.product((0, 1), repeat=6):
        errors = [bits[g] ^ bits[i + 3] for i, g in enumerate(groups)]
        if sum(errors) >= 2:
            total += math.prod(p if b else 1 - p for p, b in zip((0.2,) * 3 + (0.03,) * 3, bits))
    return total


def analyze(folder):
    separate, shared = risk([0, 1, 2]), risk([0, 0, 1])
    e = 0.2 * 0.97 + 0.8 * 0.03
    assert math.isclose(separate, 3 * e**2 - 2 * e**3)
    assert math.isclose(shared, 0.2 * 0.97**2 + 0.8 * 0.03**2 + 2 * 0.03 * 0.97 * e)
    report = json.loads((folder / 'report.json').read_bytes())
    weights, totals = {}, {}
    with gzip.open(folder / 'events.jsonl.gz', 'rt') as stream:
        for line in stream:
            s, event = json.loads(line)
            arm, cut = s['arm'], s['cut']
            spans = [(cut - 4, cut), (cut, cut + 1), (cut + 1, cut + 10),
                     (cut + 10, cut + 11), (cut + 11, cut + 20)]
            for src, (_, series) in event['held'].items():
                assert len(series) == 36
                weights.setdefault((arm, src), []).append([fmean(series[a:b]) for a, b in spans])
            lo, hi = {'stable': (0, 36), 'switch': (cut, cut + 18), 'return': (cut + 10, cut + 20)}[arm]
            for name, (queries, votes, *_) in event['actual'].items():
                row = totals.setdefault(arm + '/' + name, [0, 0, 0])
                for t in range(lo, hi):
                    labels = {s['groups'][t + 4][j] for j in queries[t]}
                    assert len(labels) in (2, 3)
                    row[0] += 1
                    row[1] += int(len(labels) == 2)
                    row[2] += int((sum(votes[t]) > 1) != s['truth'][t])
    means = {}
    for (arm, src), series in weights.items():
        assert len(series) == len(report['seeds'])
        means[arm + '/' + src] = list(map(fmean, zip(*series)))
    for src in ('blend', 'equal', 'frequency'):
        a, b, c = (means[arm + '/' + src] for arm in ('stable', 'switch', 'return'))
        assert a[:2] == b[:2] == c[:2] and b[:4] == c[:4]
    assert set(totals) == set(report['totals'])
    scores = {}
    for key, (n, dup, errors) in totals.items():
        ref = report['totals'][key]
        assert (n, dup, errors) == (ref[11] + ref[12], ref[3], ref[2])
        scores[key] = dict(n=n, duplicate=dup, actual=errors, expected=(n - dup) * separate + dup * shared)
    return dict(separate=separate, shared=shared, mean_recent=means, scores=scores)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    folder = Path(sys.argv[1])
    result = analyze(folder)
    dest = folder / 'diagnostic.json'
    if dest.exists():
        assert json.loads(dest.read_bytes()) == result
    else:
        with dest.open('x', encoding='utf8', newline='\n') as stream:
            json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write('\n')
    print(result['separate'], result['shared'], result['mean_recent'])
