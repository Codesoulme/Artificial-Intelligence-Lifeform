"""Verify a local review of complete synthetic answers independently of the generation scripts."""
import argparse
import json
from pathlib import Path

from scripts.score_spora_receipt_sources import pinned
from scripts.score_spora_ui_receipt_budget import check_batch
from spora.generation_trace import split_output

ROOT = Path(__file__).resolve().parents[1]
SHORT = ROOT/'runs/research/spora-mention-answers-v1-20261216'
PARENT = 'fe73e21ff35973f7139dc018602f213e45f24c5e7e361729ad9746eb21366a84'
PLAN = '9517fccb90bea412b1331a2247273e9780ecb04c34c7177549faa74868fe8390'


def target(row):
    context, question = row['question'].split('。')
    clauses = context.split('，')
    names = [c.split('那场')[0] for c in clauses]
    if names != row['names'] or len(set(names)) != 2 or len(names) != 2:
        raise ValueError('Unexpected mentions')
    options = {c.split('那场')[1]: name for c, name in zip(clauses, names, strict=True)}
    if set(options) != {'我要去', '我不去'} or not question.endswith('的那场活动叫什么名字？'):
        raise ValueError('Unexpected request')
    name = options[question.removesuffix('的那场活动叫什么名字？')]
    if name != row['expected']:
        raise ValueError('Incorrect target')
    return names.index(name)


def metrics(rows, labels):
    if len(rows) != 16 or any(code not in ('0', '1', '?', '-', 'X') for code in labels):
        raise ValueError('Invalid review')
    hits = [str(target(r)) == code for r, code in zip(rows, labels, strict=True)]
    result = dict(correct=sum(hits), ambiguous=labels.count('?'), unfinished=labels.count('-'),
                  outside=labels.count('X'), wrong_candidate=labels.count('0')+labels.count('1')-sum(hits))
    for key, mask in [('question', 1), ('statement', 2), ('order', 6)]:
        pairs = [(i, i ^ mask) for i in range(16) if i < (i ^ mask)]
        if any((rows[i]['expected'] == rows[j]['expected']) != (key == 'order') for i, j in pairs):
            raise ValueError('Broken pairing')
        result[key] = dict(complete=sum('-' not in (labels[i], labels[j]) for i, j in pairs),
                           correct=sum(hits[i] and hits[j] for i, j in pairs))
    return result


def inspect(tok, rows, batch, labels, limit, outside):
    meta = []
    for row, seq, code, other in zip(rows, batch, labels, outside, strict=True):
        parsed = split_output(tok, seq, True)
        if len(seq) > limit or (not parsed['ended'] and len(seq) != limit):
            raise ValueError('Unexpected answer length')
        complete = parsed['ended'] and parsed['status'] == 'observed' and bool(parsed['answer'])
        if complete != (code != '-'):
            raise ValueError('Review status contradicts completion')
        if code in ('0', '1') and row['names'][int(code)] not in parsed['answer']:
            raise ValueError('Reviewed name absent')
        if (code == 'X') != bool(other) or (other and (other in row['names'] or other not in parsed['answer'])):
            raise ValueError('Unconfirmed outside name')
        meta.append(dict(ended=parsed['ended'], body=bool(parsed['answer'])))
    return meta


def check(tok, folder, review):
    original = pinned(SHORT/'result.json', PARENT)
    result = pinned(folder/'result.json', review['result'])
    plan = pinned(folder/'plan.json', PLAN)
    rows = plan['rows']
    if (plan['parent'] != PARENT or result['protocol']['plan'] != PLAN or plan['budget'] != 768
            or rows != pinned(SHORT/'plan.json', original['protocol']['plan'])['rows']
            or original['files']['reference'] != result['files']['reference']):
        raise ValueError('Wrong source run')
    old, new = review['short'], review['long']
    print('512', metrics(rows, old))
    print('768', metrics(rows, new))
    for name, part in [('a', slice(0, 8)), ('b', slice(8, 16))]:
        left = pinned(SHORT/(name+'.json'), original['files'][name])
        right = pinned(folder/(name+'.json'), result['files'][name])
        if left['prefill'] != right['prefill']:
            raise ValueError('Input changed')
        a, b = left['sequences'], right['sequences']
        outside = [review['outside'].get(str(i)) for i in range(16)][part]
        meta = inspect(tok, rows[part], a, old[part], 512, [None]*8)
        after = inspect(tok, rows[part], b, new[part], 768, outside)
        extra, ended = check_batch(a, b, meta,
                                   ['---' if c == '-' else c for c in old[part]],
                                   ['---' if c == '-' else c for c in new[part]])
        if result['changes'][name] != dict(newly_ended=ended, extra_tokens=extra):
            raise ValueError('Unexpected continuation')
        print(name, 'extra', extra, 'new completions', ended, 'cut before body',
              sum(not m['body'] and not m['ended'] for m in after))


if __name__ == '__main__':
    from scripts.deepseek_local_baseline import AutoTokenizer, MODEL
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path)
    cli.add_argument('review', type=Path)
    args = cli.parse_args()
    check(AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False),
          args.folder, json.loads(args.review.read_bytes()))
