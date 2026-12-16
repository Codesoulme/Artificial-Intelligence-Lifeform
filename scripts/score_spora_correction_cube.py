"""Reconstruct the natural-answer contrasts by report values, not by row offsets."""
import argparse
from itertools import combinations
import json
from pathlib import Path

from scripts.score_spora_receipt_sources import pinned
from scripts.score_spora_revision_views import boxed, target
from spora.generation_trace import split_output


def recount(observations):
    facts = [triple for triple, _ in observations]
    if len(set(facts)) != 8 or len(facts) != 8 or any(len(set(axis)) != 2 for axis in zip(*facts, strict=True)):
        raise ValueError('Expected a complete binary cross')
    summary = dict(unresolved=sum(n is None for _, n in observations))
    for axis, name in enumerate(('old', 'other', 'current')):
        summary[name] = sum(values[axis] == n for values, n in observations)
        pairs = [(x, a, y, b) for (x, a), (y, b) in combinations(observations, 2)
                 if a is not None and b is not None and x[axis] != y[axis]
                 and sum(i != j for i, j in zip(x, y, strict=True)) == 1]
        summary[name+'_pairs'] = dict(comparable=len(pairs), changed=sum(a != b for _, a, _, b in pairs),
            correct=sum((a, b) == (x[2], y[2]) for x, a, y, b in pairs),
            follows=sum((a, b) == (x[axis], y[axis]) for x, a, y, b in pairs))
    return dict(summary, all_correct=summary['current'] == 8)


def score(root, pin, answers):
    from scripts.run_spora_receipt_streamed import audit

    result = pinned(root/'result.json', pin)
    plan = pinned(root/'plan.json', result['protocol']['plan'])
    if len(plan['rows']) != 32 or len(plan['histories']) != 32 or len(result['scores']) != 4:
        raise ValueError('Incomplete study')
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
    for i, recorded in enumerate(result['scores']):
        name = f'batch-{i+1}.json'
        seqs = pinned(root/name, result['files'][name])['sequences']
        observations = []
        for index, seq in zip(range(8*i, 8*i+8), seqs, strict=True):
            row, events = plan['rows'][index], plan['histories'][index]
            expected, unit, _ = target(dict(row, visible=[e['event_id'] for e in events]), events)
            values = tuple(int(e['payload']['request']['value']) for e in events)
            if values != (row['old'], row['other'], expected) or row['current'] != expected:
                raise ValueError('Changed values or target')
            parsed = split_output(tok, seq, True)
            complete = parsed['ended'] and parsed['status'] == 'observed'
            number = boxed(parsed['answer'], unit) if complete else None
            observations.append((values, number))
            if answers:
                print(index, values, number, ' '.join(parsed['answer'].split()) if complete else 'incomplete')
        summary = recount(observations)
        if summary != recorded:
            raise ValueError('Inconsistent contrast counts')
        print(name, json.dumps(summary))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('pin')
    cli.add_argument('--answers', action='store_true')
    score(**vars(cli.parse_args()))
