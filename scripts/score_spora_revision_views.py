"""Verify numbers independently of the projection and join masked final-body reviews."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import re

from scripts.score_spora_date_roles import digest, pinned
from spora.generation_trace import split_output


def boxed(body, unit):
    if body.count(r'\boxed') != 1:
        return None
    suffix = rf'(?:{re.escape(unit)}|\\text\{{\s*{re.escape(unit)}\s*\}})?'
    match = re.search(r'\\boxed\{\s*([0-9]+)\s*' + suffix + r'\s*\}', body)
    return int(match[1]) if match else None


def target(row, events):
    # The last report for each effective day wins in this synthetic stream.
    prefix = events[:2+row['stage']]
    latest = {}
    for event in prefix:
        request = event['payload']['request']
        latest[request['effective']] = (event['event_id'], int(request['value']))
    days = ['2026-03-11', '2026-03-12']
    ids, quantities = zip(*(latest[d] for d in days))
    required = 1 if row['kind'] == 'single' else 2
    visible = [e['event_id'] for e in prefix if row['mode'] != 'active' or e['event_id'] in ids]
    expected = sum(quantities[:required])
    if (row['receipt'] != prefix[-1]['event_hash'] or row['visible'] != visible
            or row['sources'] != list(ids[:required]) or row['expected'] != expected):
        raise ValueError('Evidence or target mismatch')
    facts = [e['payload']['request'] for e in prefix if e['event_id'] in ids]
    context = [(f['observed'], f['effective'], f['value']) for f in facts]
    return expected, request['field'].split(':')[1], context


def records(root, result_pin, tok):
    result = pinned(root/'result.json', result_pin)
    plan = pinned(root/'plan.json', result['protocol']['plan'])
    if plan['synthetic'] is not True or set(plan['rows']) != {'before', 'after-a', 'after-b'}:
        raise ValueError('Unexpected plan')
    items = {}
    for batch, rows in plan['rows'].items():
        output = pinned(root/(batch+'.json'), result['files'][batch])
        for offset, (row, seq, meta) in enumerate(zip(rows, output['sequences'], result['summary'][batch], strict=True)):
            key = digest([result_pin, batch, offset, row, seq, meta])[:16]
            expected, unit, context = target(row, plan['histories'][row['case']-12])
            parsed = split_output(tok, seq, True)
            body = parsed['answer']
            if meta != dict(length=len(seq), ended=parsed['ended'], status=parsed['status'], body=bool(body)):
                raise ValueError('Changed completion')
            complete = meta['ended'] and meta['body'] and meta['status'] == 'observed'
            items[key] = dict(row=row, context=context, answer=body if complete else None, expected=expected,
                              number=boxed(body, unit) if complete else None, truncated=not meta['ended'])
    if len(items) != 24:
        raise ValueError('Incomplete or duplicate cohort')
    return items


def check_code(item, code):
    if item['answer'] is None:
        if code != '-----':
            raise ValueError('Incomplete output')
        return
    # Source used, fact date, operands, operation, uncontradicted basis.
    if not re.fullmatch(r'[01?]{3}[RASO?][01]', code):
        raise ValueError('Unknown review code')
    op = 'R' if item['row']['kind'] == 'single' else 'A'
    if code[-1] == '1' and code != '111'+op+'1':
        raise ValueError('Contradictory basis')


def paired_numbers(items):
    """Post-hoc: distinguish joint correctness from coherent but stale pairs."""
    by_key = {(v['row']['case'], v['row']['mode'], v['row']['kind']): v for v in items.values()}
    if len(by_key) != len(items):
        raise ValueError('Duplicate question')
    stats = {}
    for mode in ('shared', 'history', 'active'):
        group = Counter()
        for i in range(12, 16):
            first, total = (by_key[i, mode, k] for k in ('single', 'sum'))
            if (first['row']['receipt'] != total['row']['receipt'] or first['context'] != total['context']
                    or first['row']['visible'] != total['row']['visible']):
                raise ValueError('Unmatched questions')
            second = int(next(v for _, d, v in first['context'] if d == '2026-03-12'))
            a, b = first['number'], total['number']
            if a is None or b is None:
                group['unresolved'] += 1
            elif a + second != b:
                group['inconsistent'] += 1
            elif a == first['expected'] and b == total['expected']:
                group['both_correct'] += 1
            elif mode != 'shared' and all(by_key[i, mode, k]['number'] == by_key[i, 'shared', k]['expected']
                                          for k in ('single', 'sum')):
                group['both_stale'] += 1
            else:
                group['other_wrong'] += 1
        stats[mode] = dict(group)
    return stats


def grade(items, labels):
    if set(items) != set(labels):
        raise ValueError('Detached review')
    scores = {}
    for key, item in items.items():
        code = labels[key]
        check_code(item, code)
        row = item['row']
        right = item['number'] == item['expected']
        scores[row['case'], row['kind'], row['mode']] = dict(
            complete=item['answer'] is not None, truncated=item['truncated'], parsed=item['number'] is not None,
            correct=right, source=code[0] == '1', date=code[1] == '1', operands=code[2] == '1',
            operation=code[3] == ('R' if row['kind'] == 'single' else 'A'), strict=right and code[4] == '1')
    cases, kinds, views = range(12, 16), ('single', 'sum'), ('shared', 'history', 'active')
    if len(items) != len(scores) or set(scores) != set(product(cases, kinds, views)):
        raise ValueError('Unexpected cells')
    stats = {}
    for kind, mode in product(kinds, views):
        group = Counter()
        for i in cases:
            value = scores[i, kind, mode]
            group.update(value)
            if mode != 'shared':
                group['pairs'] += int(value['strict'] and scores[i, kind, 'shared']['strict'])
            if mode == 'active':
                for metric in ('correct', 'strict'):
                    delta = value[metric] - scores[i, kind, 'history'][metric]
                    group[metric+'_gain'] += int(delta > 0)
                    group[metric+'_loss'] += int(delta < 0)
        stats[kind+'/'+mode] = dict(group)
    return stats


def main():
    from scripts.audit_spora_revision_views import audit
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('result')
    cli.add_argument('--review', type=Path)
    args = cli.parse_args()
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
    items = records(args.root, args.result, tok)
    if args.review:
        review = json.loads(args.review.read_bytes())
        if review['result'] != args.result or review['source'] != 'synthetic_project_review_masked_views':
            raise ValueError('Wrong result')
        labels = review['labels']
        stats = grade(items, labels)
        for key, item in items.items():
            row = item['row']
            print(key, row['case'], row['kind'], row['mode'], item['expected'], item['number'], labels[key])
        print(json.dumps(dict(metrics=stats, posthoc=paired_numbers(items))))
    else:
        for key, item in sorted(items.items()):
            print(key, item['row']['text'].splitlines()[-1], item['context'])
            print(' '.join(item['answer'].split()) if item['answer'] else '-----')


if __name__ == '__main__':
    main()
