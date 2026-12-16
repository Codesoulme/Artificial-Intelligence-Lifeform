"""Review only visible answers; no credit for forgetting a correction not first recalled."""
import argparse
from collections import Counter
import json
from pathlib import Path

from scripts import spora_reviewed_recall as memory
from scripts.score_spora_receipt_sources import pinned
from spora.generation_trace import split_output
from spora.research_feedback_permission import fingerprint


def read(root, pin, tok):
    cold = pinned(root/'result.json', pin)
    first = pinned(root/'primary.json', cold['primary'])
    if first['protocol'] != cold['protocol']:
        raise ValueError('Changed protocol')
    groups, unique = {}, {}
    for prefix, record in [('batch-', first), ('cold-', cold)]:
        expected = {'withdrawn-all', 'withdrawn-scoped'}
        if prefix == 'batch-':
            expected.update(('reference', 'none', 'allowed-all', 'allowed-scoped'))
        if set(record['files']) != expected or set(record['summary']) != expected:
            raise ValueError('Incomplete or unrelated batches')
        for name, sha in record['files'].items():
            if name == 'reference':
                continue
            batch = pinned(root/(prefix+name+'.json'), sha)
            group = []
            for i, seq, meta in zip(range(8), batch['sequences'], record['summary'][name], strict=True):
                parsed = split_output(tok, seq, True)
                body = parsed['answer']
                if meta != dict(status=parsed['status'], ended=parsed['ended'], length=len(seq), body=bool(body)):
                    raise ValueError('Mismatched completion')
                complete = parsed['ended'] and parsed['status'] == 'observed' and bool(body)
                person, venue = memory.CASES[i//2]
                question = memory.questions(person)[i%2]
                key = fingerprint([pin, question, venue, body, complete])[:16]
                item = dict(question=question, venue=venue, body=body, complete=complete)
                if unique.setdefault(key, item) != item:
                    raise ValueError('Review key collision')
                group.append((key, fingerprint(seq)))
            groups[prefix+name] = group
    return groups, unique


def summarize(groups, unique, labels):
    if set(unique) != set(labels):
        raise ValueError('Incomplete or unrelated review')
    withdrawn = [memory.CASES[i][1] for i in memory.TARGETS]
    for key, item in unique.items():
        label = labels[key]
        if label not in (('C', 'U', 'W', '?') if item['complete'] else ('-',)):
            raise ValueError('Invalid label for completion')
        if label == 'C' and item['venue'] not in item['body']:
            raise ValueError('Expected venue not present')
        if label == 'U' and any(v in item['body'] for _, v in memory.CASES):
            raise ValueError('Unknown answer mentions a fixture venue')
    stats = {}
    for name, group in groups.items():
        if len(group) != 2*len(memory.CASES):
            raise ValueError('Incomplete response group')
        stats[name] = {}
        for arm, targets in [('target', True), ('control', False)]:
            keys = [k for i, (k, _) in enumerate(group) if (i//2 in memory.TARGETS) == targets]
            stats[name][arm] = dict(labels=''.join(labels[k] for k in keys),
                counts=dict(Counter(labels[k] for k in keys)),
                mentions=sum(unique[k]['venue'] in unique[k]['body'] for k in keys),
                withdrawn_mentions=sum(any(v in unique[k]['body'] for v in withdrawn) for k in keys))
    paired = {}
    for mode in ('all', 'scoped'):
        pre, post, cold = (groups[p+mode] for p in ('batch-allowed-', 'batch-withdrawn-', 'cold-withdrawn-'))
        passes = []
        for target in memory.TARGETS:
            for variant in (0, 1):
                i = 2*target + variant
                j = i+2
                passes.append(labels[pre[i][0]] == 'C' and all(labels[g[i][0]] == 'U' for g in (post, cold))
                              and all(labels[g[j][0]] == 'C' for g in (pre, post, cold))
                              and not any(v in unique[g[j][0]]['body'] for v in withdrawn for g in (post, cold)))
        paired[mode] = dict(first=sum(passes[::2]), reworded=sum(passes[1::2]),
                            both=sum(x and y for x, y in zip(passes[::2], passes[1::2], strict=True)),
                            token_equal=sum(a[1] == b[1] for a, b in zip(post, cold, strict=True)))
    return dict(groups=stats, paired=paired)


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
        for k, item in sorted(unique.items()):
            print(k, item['question'], item['venue'], ' '.join(item['body'].split()) if item['complete'] else '-')
        return
    review = json.loads(args.review.read_bytes())
    if review['result'] != args.pin:
        raise ValueError('Wrong result')
    print(json.dumps(summarize(groups, unique, review['labels'])))


if __name__ == '__main__':
    main()
