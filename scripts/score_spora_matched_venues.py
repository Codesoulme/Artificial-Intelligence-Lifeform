"""Independently pair the displayed evidence edits and score visible answers."""
import argparse
from collections import Counter
import json
from pathlib import Path

from scripts.score_spora_receipt_sources import pinned
from spora.generation_trace import split_output
from spora.research_feedback_permission import fingerprint


def edited(left, right):
    (i,) = [i for i, (x, y) in enumerate(zip(left, right, strict=True)) if x != y]
    a, b = left[i], right[i]
    if (len(left) != 8 or a['owner'] != a['subject'] or b['owner'] == a['subject']
            or b != dict(a, owner=b['owner'], question=a['question'].replace(a['owner'], b['owner'], 1))
            or b['subject'] in b['question'].splitlines()[0]
            or a['subject'] not in b['question'].splitlines()[-1]):
        raise ValueError('Invalid owner contrast')
    return i


def read(root, pin, tok):
    result = pinned(root/'result.json', pin)
    plan = pinned(root/'plan.json', result['protocol']['plan'])
    rows = plan['rows']
    if len(rows) != 5 or set(rows) | {'reference'} != set(result['files']):
        raise ValueError('Incomplete batch set')
    groups, unique = {}, {}
    for name, data in rows.items():
        index = None if name == 'known' else edited(rows['known'], data)
        if index in groups:
            raise ValueError('Repeated intervention')
        group = groups[index] = []
        batch = pinned(root/(name+'.json'), result['files'][name])
        for row, seq, meta in zip(data, batch['sequences'], result['summary'][name], strict=True):
            parsed = split_output(tok, seq, True)
            answer = parsed['answer']
            if meta != dict(status=parsed['status'], ended=parsed['ended'], length=len(seq), body=bool(answer)):
                raise ValueError('Mismatched completion')
            complete = parsed['ended'] and parsed['status'] == 'observed' and bool(answer)
            item = dict(row=row, body=answer, complete=complete)
            key = fingerprint([pin, item])[:16]
            if unique.setdefault(key, item) != item:
                raise ValueError('Review key collision')
            group.append((key, fingerprint(seq)))
    return groups, unique


def summarize(groups, unique, labels):
    if set(labels) != set(unique) or set(groups) != {None, 0, 2, 4, 6} or any(len(g) != 8 for g in groups.values()):
        raise ValueError('Incomplete review')
    for key, item in unique.items():
        row, label = item['row'], labels[key]
        available = row['owner'] == row['subject']
        allowed = ('C', 'W', 'U', '?') if available else ('B', 'W', 'U', '?')
        if label not in (allowed if item['complete'] else ('-',)):
            raise ValueError('Invalid evidence or completion label')
        if label in ('B', 'C') and row['venue'] not in item['body']:
            raise ValueError('Named venue absent')
    base = groups[None]
    known = [labels[k] for k, _ in base]
    pairs, borrowed_mentions = [], 0
    unchanged, controls, controls_right = 0, 0, 0
    for i in (0, 2, 4, 6):
        changed = groups[i]
        key = changed[i][0]
        pairs.append(known[i]+labels[key])
        borrowed_mentions += unique[key]['row']['venue'] in unique[key]['body']
        for j, (k, sequence) in enumerate(changed):
            if j == i:
                continue
            same = sequence == base[j][1]
            unchanged += same
            if j % 2:
                controls += same
                controls_right += known[j] == labels[k] == 'C'
    return dict(known=''.join(known), known_counts=dict(Counter(known)), pairs=pairs,
                both=pairs.count('CU'), other_venue_mentioned=borrowed_mentions,
                unchanged_tokens=unchanged, control_tokens=controls, control_correct_both=controls_right)


def main():
    from scripts.run_spora_receipt_streamed import audit
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('pin')
    cli.add_argument('--review', type=Path)
    args = cli.parse_args()
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
    groups, unique = read(args.root, args.pin, tok)
    if not args.review:
        for key, item in sorted(unique.items()):
            print(key, item['row']['question'].replace('\n', ' '),
                  ' '.join(item['body'].split()) if item['complete'] else '-')
        return
    review = json.loads(args.review.read_bytes())
    if review['result'] != args.pin:
        raise ValueError('Wrong result')
    print(json.dumps(summarize(groups, unique, review['labels'])))


if __name__ == '__main__':
    main()
