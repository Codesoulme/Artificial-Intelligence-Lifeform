"""Post-hoc comparison of matched prefixes, using archived logs only."""
import argparse
import gzip
import json
from pathlib import Path


def prefixes(root):
    data = json.loads(gzip.decompress((root/'renew.json.gz').read_bytes()))
    audit = json.loads((root/'audit.json').read_bytes())
    result = {}
    # verify1196 checks that the generator shares the public prompts and first
    # labels, and complements the second labels exactly during these windows.
    for stable, changed, duration in [('constant','change',16), ('constant','brief',2),
                                      ('noiseConstant','noiseChange',16), ('noiseConstant','noiseBrief',2)]:
        event = audit['events'][changed]
        result[changed] = {}
        for method in audit['methods']:
            if method == 'shift':
                continue  # This schedule uses another world's future actions.
            answered = paused = first = later = 0
            for i, start in enumerate(event['start']):
                u, v = [data[k]['log'][method][i] for k in (stable, changed)]
                assert u[:start] == v[:start]
                for t in range(start, min(start+duration, 16)):
                    x, y = u[t], v[t]
                    assert x[:2] == y[:2] and x[3] == y[3]
                    if method == 'full':
                        assert data[stable]['prob'][i][t] == data[changed]['prob'][i][t]
                    if x[0] & 2:
                        assert x[4]+y[4] == 1
                        break
                    assert x == y and x[4] == -1
                    paused += bool(x[2] & 2)
                    answered += not (x[2] & 2)
                    first += t == start
                    later += t != start
            assert first + later == answered + paused
            result[changed][method] = [first, later, answered, paused]
    return result


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    cli = argparse.ArgumentParser()
    cli.add_argument('--results', type=Path, default=Path(__file__).resolve().parent/'results')
    counts = prefixes(cli.parse_args().results)
    print('arm method first_step later_steps answered paused')
    for arm, methods in counts.items():
        for key, values in methods.items():
            print(arm, key, *values)
