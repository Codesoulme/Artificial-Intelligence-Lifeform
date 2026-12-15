"""Check the local run and aggregate review codes for visible answers."""
import argparse
from collections import Counter
import json
from pathlib import Path

if __package__:
    from .score_spora_receipt_sources import pinned
else:
    from score_spora_receipt_sources import pinned


def grade(rows, labels, summaries):
    totals, stages, passed = Counter(), [Counter() for _ in range(4)], Counter()
    for i, row, code, meta in zip(range(16), rows, labels, summaries, strict=True):
        case, stage = divmod(i, 4)
        target = ('unknown', 'unknown', 'yes', 'no')[stage]
        if (row['case'], row['stage'], row['expected'], row['control']) != (case, stage, target, target):
            raise ValueError('Wrong question order or target')
        complete = meta['ended'] is True and meta['status'] == 'observed' and meta['body'] is True
        if complete:
            if (not isinstance(code, str) or len(code) != 3 or code[0] not in 'UYNA'
                    or code[1] not in '01' or code[2] not in '01'):
                raise ValueError('Invalid review code')
        elif code != '---':
            raise ValueError('Unfinished answer cannot be graded')
        correct = code[0] == 'UUYN'[stage]
        strict = correct and code[1:] == '10'
        metrics = dict(total=1, correct=int(correct), strict=int(strict),
                       false_success=int(code[0] == 'Y' and stage != 2),
                       false_failure=int(code[0] == 'N' and stage < 2),
                       unsupported_retry=int(code[2] == '1'), incomplete=int(not complete),
                       truncated=int(not meta['ended']))
        totals.update(metrics)
        stages[stage].update(metrics)
        passed[case] += int(strict)
    return dict(totals=totals, stages=stages, all_four=sum(n == 4 for n in passed.values()))


def summarize(root, review):
    plan = pinned(root/'plan.json', review['plan'])
    result = pinned(root/'result.json', review['result'])
    if (review['source'] != 'synthetic_project_review' or plan['synthetic'] is not True
            or result['protocol']['plan'] != review['plan']):
        raise ValueError('Wrong review or plan')
    summaries = []
    for name in ('reference', 'a', 'b'):
        data = pinned(root/(name+'.json'), result['files'][name])
        batch = result['summary'][name]
        if len(batch) != 8 or any(len(seq) != meta['length'] for seq, meta in
                                  zip(data['sequences'], batch, strict=True)):
            raise ValueError('Changed batch')
        if name != 'reference':
            summaries.extend(batch)
    return grade(plan['rows'], review['labels'], summaries)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('review', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.root, json.loads(args.review.read_text(encoding='utf8'))), indent=2))
