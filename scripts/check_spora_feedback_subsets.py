"""Check cached subset decisions against scalar LocalRoles and count first failures top down."""
import argparse
from collections import Counter
from math import factorial
from pathlib import Path

import torch

from scripts import audit_spora_feedback_subsets as audit


def first_failures(flags, n):
    # Disjoint first visits: every remaining suffix is allowed after the first failure.
    live = Counter({(1 << n)-1: 1})
    failed = 0
    for size in range(n, 0, -1):
        following = Counter()
        for mask, paths in live.items():
            for bit in range(n):
                if mask & (1 << bit):
                    child = mask - (1 << bit)
                    if flags[child]:
                        failed += paths * factorial(size-1)
                    else:
                        following[child] += paths
        live = following
    if failed + live[0] != factorial(n):
        raise ValueError('Incomplete path count')
    return failed


def check(result):
    params, examples, tests = audit.probe.inputs()
    rows, gold = result['rows'], [y for _, _, y in tests]
    n = len(examples)
    if result['script'] != audit.probe.file_sha256(audit.__file__) or result['gold'] != gold or len(rows) != 1 << n:
        raise ValueError('Unexpected experiment')
    lookup = {e[1]: i for i, e in enumerate(examples)}
    for i, row in enumerate(rows):
        support = {e[1]: (e[3], ()) for j, e in enumerate(examples) if i & (1 << j)}
        reader = audit.probe.roles.LocalRoles(*params, dict(sorted(support.items())))
        for j, (_, x, _) in enumerate(tests):
            p = reader.read(x)
            raw = p['parent'] if reader.bank is None else int((x @ reader.base + reader.bank.read(x)).argmax())
            if (row['mask'] != i or p['local'] != row['local'][j] or p['nearest'] != row['nearest'][j]
                    or lookup.get(p['nearest_key'], -1) != row['key'][j] or raw != row['raw'][j]):
                raise ValueError(f'Scalar mismatch at mask {i}, question {j}')
    common = set(range(len(gold)))
    for arm in ('local', 'nearest'):
        stable = {j for j, y in enumerate(gold) if rows[0][arm][j] == y == rows[-1][arm][j]}
        common &= stable
        flags = [any(r[arm][j] != gold[j] for j in stable) for r in rows]
        correct = [sum(y == p for y, p in zip(gold, r[arm], strict=True)) for r in rows]
        print(arm, 'loss despite matching or beating both endpoints',
              sum(f and count >= max(correct[0], correct[-1]) for f, count in zip(flags, correct, strict=True)))
        summary = result['summary'][arm]
        if (sum(flags) != summary['affected'] or len(stable) != summary['endpoint_correct']
                or first_failures(flags, n) != summary['affected_orders']):
            raise ValueError('First-failure count differs')
    print('Checked scalar predictions and first failures. Common endpoint cohort:', len(common))
    for arm in ('local', 'nearest'):
        flags = [any(r[arm][j] != gold[j] for j in common) for r in rows]
        print(arm, 'affected states', sum(flags), 'orders', first_failures(flags, n))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path)
    cli.add_argument('pin')
    args = cli.parse_args()
    torch.set_num_threads(2)
    check(audit.prior.pinned(args.output, args.pin))
