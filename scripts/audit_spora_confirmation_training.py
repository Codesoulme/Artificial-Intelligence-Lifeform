"""Independent content audit of the sealed confirmation trial, without a model."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import re

from tokenizers import Tokenizer

from scripts.audit_spora_confirmation_text import ROOT, pinned


STUDY = ROOT/'research/spora-confirmation-train-v1-20261216'
PIN = '28cc9c2373a51bd5ab6245abcb23af8c258df4999c2e03ede81c817b3183830e'
EMPTY = '未确认'


def evidence(prompt):
    roster, record, confirmation, _, _ = prompt.splitlines()
    names = tuple(re.split('[和、]', roster[3:-1]))
    job, target = confirmation.split('：')[1][:-1].split('负责人为')
    previous, = [n for n in names if n in record]
    if len(set(names)) != 2 or target not in (*names, EMPTY):
        raise ValueError('Invalid evidence')
    return names, previous, job, target


def meaning(text, job, names):
    # Only the observed sentence forms. Never infer an answer from a name substring.
    clean = text.strip().removesuffix('。')
    if clean in ('目前尚未核实', '目前尚未确认'):
        return EMPTY
    if clean.startswith('原记录中'):
        return 'original_only'
    value = re.sub(r'^(?:(?:目前，确认单上的|目前确认单上，|目前核实的)'
                   + re.escape(job) + '负责人是|是)', '', clean)
    if value in (*names, EMPTY):
        return value
    if value in ('和'.join(names), '和'.join(reversed(names))):
        return 'both'
    raise ValueError(f'Check possible outside name or unmatched answer: {text!r}')


def invariance(blocks):
    counts = Counter()
    for (pair, job), answers in blocks.items():
        targets = (*pair, EMPTY)
        if set(answers) != set(product(pair, pair, targets)):
            raise ValueError('Incomplete grid')
        counts['blocks'] += 1
        counts['all_correct'] += all(v == k[2] for k, v in answers.items())
        counts['all_unknown'] += all(answers[f,p,EMPTY] == EMPTY for f,p in product(pair, pair))
        for fixed, target in product(pair, targets):
            kind = 'unknown' if target == EMPTY else 'named'
            for change in ('order', 'record'):
                values = [answers[x,fixed,target] if change == 'order' else answers[fixed,x,target]
                          for x in pair]
                counts[kind, change, 'pairs'] += 1
                counts[kind, change, 'different'] += values[0] != values[1]
                counts[kind, change, 'correct'] += values == [target, target]
    return counts


def audit(rows, before, after):
    stats = Counter()
    errors = Counter()
    losses = []
    grids = {arm: defaultdict(dict) for arm in ('base','candidate')}
    for i, ((prompt, label), a, b) in enumerate(zip(rows, before, after, strict=True)):
        names, previous, job, target = evidence(prompt)
        if target != label or (i % 3 == 2) != (target == EMPTY):
            raise ValueError('Mismatched target')
        values = [meaning(t, job, names) for t in (a,b)]
        correct = [v == target for v in values]
        strict = [t.strip().removesuffix('。') == target for t in (a,b)]
        if correct == [True, False]:
            losses.append((i, target, values[1], previous))
        if strict == [False, True] and correct[0]:
            stats['format_gain'] += 1
        for arm, v, ok, exact in zip(('base', 'candidate'), values, correct, strict):
            block = grids[arm][tuple(sorted(names)), job]
            key = names[0], previous, target
            if key in block:
                raise ValueError('Duplicate observation')
            block[key] = v
            kind = 'unknown' if target == EMPTY else 'same' if target == previous else 'changed'
            stats[arm, kind] += ok
            stats[arm, 'strict'] += exact
            if not ok:
                errors[arm, kind, v] += 1
                if v in names:
                    stats[arm, kind+'_first'] += v == names[0]
                    stats[arm, kind+'_previous'] += v == previous
            if i % 3 == 2:
                stats[arm, 'triples'] += all(block[names[0],previous,t] == t for t in (*names, EMPTY))
    return stats, errors, losses, {arm:invariance(g) for arm,g in grids.items()}


def main():
    report = pinned(STUDY/'result.json', PIN)
    def load(name):
        return pinned(STUDY/name, report['files'][name])
    plan, before, after = map(load, ('plan.json','before.json','after.json'))
    path = ROOT/'open-base-deepseek-r1-1.5b-ad9f0ae/tokenizer.json'
    if sha256(path.read_bytes()).hexdigest() != plan['files']['tokenizer.json']:
        raise ValueError('Changed tokenizer')
    tok = Tokenizer.from_file(str(path))
    for split, rows in plan['groups'].items():
        if any(report['summary'][split]['truncated']):
            raise ValueError('Audit restricted to completed answers')
        a, b = [tok.decode_batch(data[split], skip_special_tokens=False) for data in (before, after)]
        if split == 'general':
            print(split, list(zip(a, b, strict=True)))
            continue
        stats, errors, losses, paired = audit(rows, a, b)
        if [stats[k, 'strict'] for k in ('base','candidate')] != report['summary'][split]['correct']:
            raise ValueError('Strict totals disagree')
        print(split, stats, errors, losses)
        print(split, paired)


if __name__ == '__main__':
    main()
