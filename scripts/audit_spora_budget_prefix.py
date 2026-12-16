"""Offline paired audit of two sealed synthetic runs. Print aggregate data only."""
from collections import defaultdict
import json
from statistics import median

from scripts import score_spora_mention_budget as mention
from scripts import score_spora_ui_receipt_budget as receipt
from scripts.score_spora_receipt_sources import pinned
from spora.generation_trace import split_output

ROOT = mention.ROOT
RUNS = ROOT/'runs/research'
MENTION = 'a7b426c13156c83907804e5e21cff79af5ced3275dbcc8137909d779c6b6c047'
OWNER = '5c73b48c2564abfc517f7d4ea481590658b0029390ace47a8ad4190cdba8cd29'
REVIEW = 'c8b9feca13ee1c09d3cf4d6853e46191b6149c00e0562034aea0b2a17be14540'


def batches():
    longer = RUNS/'spora-mention-budget-v1-20261216'
    parent = pinned(mention.SHORT/'result.json', mention.PARENT)
    child = pinned(longer/'result.json', MENTION)
    for name in ('a', 'b'):
        yield ('mention', 768, pinned(mention.SHORT/(name+'.json'), parent['files'][name]),
               pinned(longer/(name+'.json'), child['files'][name]))
    partial = RUNS/'spora-ui-receipt-budget-v1-20261216'
    owner = pinned(receipt.BASE/'result.json', OWNER)
    review = pinned(ROOT/'reports/spora-ui-receipt-budget-review-20261216.json', REVIEW)
    plan = pinned(partial/'plan.json', review['plan'])
    if (plan['parent'] != OWNER or plan['budget'] != 1024
            or set(p.name for p in partial.iterdir()) != {'plan.json', 'reference.json', 'a.json'}
            or review['reference'] != owner['files']['reference']):
        raise ValueError('Unexpected partial run')
    pinned(partial/'reference.json', review['reference'])
    yield ('receipt_a', 1024, pinned(receipt.BASE/'a.json', owner['files']['a']),
           pinned(partial/'a.json', review['a']))


def periodic_tail(ids):
    # Longest exact suffix with at least three full copies, allowing a partial cycle.
    best = 0
    for lag in range(1, len(ids)//3+1):
        span = lag
        while span < len(ids) and ids[-span-1] == ids[-span-1+lag]:
            span += 1
        if span >= 3*lag:
            best = max(best, span)
    return best


def grams(ids):
    return set(zip(ids, ids[1:], ids[2:], ids[3:]))


def stage(tok, ids, limit):
    if not ids or len(ids) > limit or tok.eos_token_id in ids[:-1]:
        raise ValueError('Invalid length or embedded EOS')
    parsed = split_output(tok, ids, True)
    if parsed['status'] not in ('observed', 'unclosed'):
        raise ValueError('Invalid boundary')
    if parsed['ended']:
        if not parsed['answer']:
            raise ValueError('Ended without answer')
        return 'complete'
    if len(ids) != limit:
        raise ValueError('Short unfinished output')
    return 'body' if parsed['answer'] else 'before'


def measure(prefix, full):
    seen = grams(prefix)
    return dict(repeated=1-len(seen)/(len(prefix)-3), tail=periodic_tail(prefix),
                final_tail=periodic_tail(full), new=len(grams(full)-seen), added=len(full)-len(prefix))


def aggregate(tok, data):
    groups = defaultdict(list)
    excluded = defaultdict(int)
    for task, limit, old, new in data:
        if old['prefill'] != new['prefill']:
            raise ValueError('Changed inputs')
        left, right = old['sequences'], new['sequences']
        a = [stage(tok, row, 512) for row in left]
        b = [stage(tok, row, limit) for row in right]
        receipt.check_batch(left, right, [dict(ended=s == 'complete') for s in a], a, b)
        for prefix, seq, start, end in zip(left, right, a, b, strict=True):
            if start == 'complete':
                excluded[task] += 1
                continue
            full = seq[:-1] if end == 'complete' else seq
            groups[f'{task}/{start}/{end}'].append(measure(prefix, full))
    summary = {}
    for key, rows in sorted(groups.items()):
        rates = [r['repeated'] for r in rows]
        summary[key] = dict(n=len(rows), repeat_pct=[round(x(rates)*100, 2) for x in (min, median, max)],
                            new=sum(r['new'] for r in rows), added=sum(r['added'] for r in rows),
                            **{k: dict(max=max(r[k] for r in rows), ge32=sum(r[k] >= 32 for r in rows))
                               for k in ('tail', 'final_tail')})
    return dict(excluded=dict(excluded), groups=summary)


if __name__ == '__main__':
    from scripts.deepseek_local_baseline import AutoTokenizer, MODEL
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    print(json.dumps(aggregate(tok, batches()), indent=2))
