"""Compare two pinned receipt runs independently of the replay code."""
import argparse
import json
from pathlib import Path

from scripts import score_spora_ui_receipt_owner as owner

pinned = owner.delivery.pinned
ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'runs/research/spora-ui-receipt-owner-v1-20261216'
REVIEW = ROOT/'reports/spora-ui-receipt-owner-review-20261216.json'


def check_batch(old, new, meta, labels, revised):
    if len(old) != 8:
        raise ValueError('Wrong batch size')
    added = ended = 0
    for a, b, before, left, right in zip(old, new, meta, labels, revised, strict=True):
        if before['ended']:
            if a != b or left != right:
                raise ValueError('Original completion or judgment changed')
        elif len(a) != 512 or not 512 < len(b) <= 1024 or a != b[:512]:
            raise ValueError('Different prefix or budget')
        else:
            added += len(b)-512
            ended += right != '---'
    return added, ended


def partial_metrics(rows, labels, meta):
    if not len(rows) == len(labels) == len(meta) == 8:
        raise ValueError('Expected first batch only')
    counts = dict(available=8, missing=8, complete=0, correct=0, strict=0, unknown_as_no=0,
                  success_as_no=0, false_success=0, unsupported_retry=0, both_complete=0, strict_pairs=0)
    for i, (row, code, item) in enumerate(zip(rows, labels, meta, strict=True)):
        match = owner.QUESTION.fullmatch(row['question'])
        if not match:
            raise ValueError('Question format changed')
        _, reported, outcome, target = match.groups()
        expected = 'U' if reported != target else ('Y' if outcome == '执行成功' else 'N')
        if (row['case'], row['stage'], expected) != (i//4, i%4, 'UUYN'[i%4]):
            raise ValueError('Changed first batch order')
        complete = item['ended'] and item['body'] and item['status'] == 'observed'
        if not complete:
            if code != '---':
                raise ValueError('Cannot grade an incomplete answer')
            continue
        if (not isinstance(code, str) or len(code) != 3 or code[0] not in 'UYNA'
                or code[1] not in '01' or code[2] not in '01'):
            raise ValueError('Invalid code')
        counts['complete'] += 1
        counts['correct'] += code[0] == expected
        counts['strict'] += code == expected+'10'
        counts['unknown_as_no'] += code[0] == 'N' and expected == 'U'
        counts['success_as_no'] += code[0] == 'N' and expected == 'Y'
        counts['false_success'] += code[0] == 'Y' and expected != 'Y'
        counts['unsupported_retry'] += code[2] == '1'
        if i % 4 >= 2:
            counts['both_complete'] += labels[i-2] != '---'
            counts['strict_pairs'] += labels[i-2] == 'U10' and code == expected+'10'
    return counts


def stopped_run(root, review):
    from scripts import audit_spora_ui_receipt_budget as trial
    if (review['status'] != 'stopped_cuda_oom_before_batch_b_saved'
            or set(p.name for p in root.iterdir()) != {'plan.json', 'reference.json', 'a.json'}):
        raise ValueError('Not the stopped first-batch run')
    previous = json.loads(REVIEW.read_bytes())
    if previous['result'] != trial.PIN:
        raise ValueError('Wrong original review')
    owner.summarize(BASE, previous)
    trial.audit.check_files()
    tok = trial.audit.transformers.AutoTokenizer.from_pretrained(
        trial.audit.MODEL, local_files_only=True, trust_remote_code=False)
    plan, batches, old = trial.prepare(tok)
    if (pinned(root/'plan.json', review['plan']) != plan
            or pinned(root/'reference.json', review['reference']) != old['reference']):
        raise ValueError('Changed plan or reference')
    data = pinned(root/'a.json', review['a'])
    with trial.extended():
        meta = trial.study.verify_batch(tok, batches['a'], data)
    if old['a']['prefill'] != data['prefill']:
        raise ValueError('Changed prefill')
    baseline = pinned(BASE/'result.json', trial.PIN)['summary']['a']
    tokens, extra = check_batch(old['a']['sequences'], data['sequences'], baseline,
                                previous['labels'][:8], review['labels'])
    rows = plan['rows'][:8]
    return dict(status=review['status'], extra_tokens=tokens, newly_complete=extra,
                before=partial_metrics(rows, previous['labels'][:8], baseline),
                after=partial_metrics(rows, review['labels'], meta))


def summarize(base, root, previous, review):
    before, after = owner.summarize(base, previous), owner.summarize(root, review)
    parent = pinned(base/'plan.json', previous['plan'])
    plan = pinned(root/'plan.json', review['plan'])
    if (parent['budget'] != 512 or plan['budget'] != 1024 or plan['parent'] != previous['result']
            or plan['parent_plan'] != previous['plan'] or plan['reference_limit'] != 512
            or any(plan[k] != v for k, v in parent.items() if k != 'budget')):
        raise ValueError('Not the same trial')
    baseline = pinned(base/'result.json', previous['result'])
    replay = pinned(root/'result.json', review['result'])
    if (replay['protocol'] != dict(baseline['protocol'], plan=review['plan'])
            or replay['files']['reference'] != baseline['files']['reference']
            or not 0 < replay['peak'] <= 3560*1024**2):
        raise ValueError('Protocol, reference or memory limit changed')
    tokens, newly_complete = 0, 0
    for i, name in enumerate(('a', 'b')):
        old = pinned(base/(name+'.json'), baseline['files'][name])
        new = pinned(root/(name+'.json'), replay['files'][name])
        if old['prefill'] != new['prefill']:
            raise ValueError('Different inputs')
        block = slice(i*8, i*8+8)
        extra, complete = check_batch(old['sequences'], new['sequences'], baseline['summary'][name],
                                      previous['labels'][block], review['labels'][block])
        tokens += extra
        newly_complete += complete
    if newly_complete != before['totals']['incomplete']-after['totals']['incomplete']:
        raise ValueError('Changed completion count')
    pairs = [(i, i+2) for i in range(16) if i % 4 < 2]
    labels = review['labels']
    return dict(extra_tokens=tokens, newly_complete=newly_complete,
                both_complete=sum(labels[i] != '---' and labels[j] != '---' for i, j in pairs),
                before=before['totals'], after=after)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('review', type=Path)
    cli.add_argument('--stopped', action='store_true')
    args = cli.parse_args()
    review = json.loads(args.review.read_bytes())
    result = (stopped_run(args.root, review) if args.stopped else
              summarize(BASE, args.root, json.loads(REVIEW.read_bytes()), review))
    print(json.dumps(result, indent=2))
