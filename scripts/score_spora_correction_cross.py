"""Recount by actual evidence, independent of the planned factor flags and row order."""
import argparse
from itertools import combinations
import json
from pathlib import Path

from scripts.score_spora_receipt_sources import pinned
from scripts.score_spora_revision_views import boxed, target
from spora.generation_trace import split_output


def evidence(row, events):
    value, unit, _ = target(dict(row, visible=[e['event_id'] for e in events]), events)
    old, other, current = (int(e['payload']['request']['value']) for e in events)
    lines = row['text'].splitlines()
    first, middle, last = (int(line.rsplit('为', 1)[1].removesuffix(unit+'。')) for line in lines[:-1])
    if (middle != other or {first, last} != {old, current} or current != value
            or len({old, other, current}) != 3 or min(old, current) < other < max(old, current)):
        raise ValueError('Displayed values disagree with history')
    far = max((old, current), key=lambda n: abs(n-other))
    return dict(first=first, last=last, current=current, old=old, other=other,
                larger=max(old, current), smaller=min(old, current), far=far, near=old+current-far)


def recount(records):
    if len(records) != 8:
        raise ValueError('Expected one complete scenario')
    rules = ('old', 'current', 'other', 'first', 'last', 'larger', 'smaller', 'near', 'far')
    matches = {k: sum(r[k] == n for r, n in records) for k in rules}
    counts = {k: dict(comparable=0, changed=0, correct=0) for k in ('swap', 'reverse', 'high')}
    for (left, a), (right, b) in combinations(records, 2):
        if None in (a, b):
            continue
        changes = [k for k, changed in (
            ('swap', left['current'] != right['current']),
            ('high', left['other'] != right['other']),
            ('reverse', (left['current'] == left['first']) != (right['current'] == right['first'])),
        ) if changed]
        if len(changes) == 1:
            metric = counts[changes[0]]
            metric['comparable'] += 1
            metric['changed'] += a != b
            metric['correct'] += (a, b) == (left['current'], right['current'])
    return dict(matches=matches, unresolved=sum(n is None for _, n in records), **counts)


def score(root, pin):
    from scripts.run_spora_receipt_streamed import audit

    result = pinned(root/'result.json', pin)
    plan = pinned(root/'plan.json', result['protocol']['plan'])
    histories = {events[-1]['event_hash']: events for events in plan['histories']}
    if len(plan['rows']) != 32 or len(histories) != 16 or len(result['scores']) != 4:
        raise ValueError('Incomplete cohort')
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
    for i, saved in enumerate(result['scores']):
        name = f'batch-{i+1}.json'
        seqs = pinned(root/name, result['files'][name])['sequences']
        records = []
        for row, seq in zip(plan['rows'][8*i:8*i+8], seqs, strict=True):
            rules = evidence(row, histories[row['receipt']])
            parsed = split_output(tok, seq, True)
            complete = parsed['ended'] and parsed['status'] == 'observed'
            number = boxed(parsed['answer'], row['unit']) if complete else None
            records.append((rules, number))
        report = dict(recount(records), numbers=[n for _, n in records])
        if report != saved:
            raise ValueError('Contrast mismatch')
        print(name, json.dumps(report))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('pin')
    score(**vars(cli.parse_args()))
