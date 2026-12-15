"""Compare final numbers under fixed prompts and recorded reasoning prefixes."""
import argparse
import json
from pathlib import Path
import re

from scripts.audit_spora_reason_transfer import ARMS, PLAN, RESULT, pinned, rows, split_prefix


TRANSFER = '6072ea35bb0356a7a669195da065f0cbe535efcce4514a79fc3126303cba4f25'
PROTOCOL = '94d742c241033e4415c7c513735f0f5c422d86ff4f003f2f3291a0240a195f6e'


def answer(body, tokenizer, eos):
    if not body or body[-1] != eos or eos in body[:-1]:
        return None
    text = tokenizer.decode(body[:-1], skip_special_tokens=False)
    matches = re.findall(r'\\boxed\{(\d+)\}', text)
    if '<think>' in text or '</think>' in text or len(matches) != 1:
        return None
    return int(matches[0])


def compare(prefixes, original, replay, exact, outputs, targets, offset):
    if offset not in (1, 2) or any(len(values) != 16 for values in (
            prefixes, original, replay, exact, outputs, targets)):
        raise ValueError('Expected a complete paired arm')
    records = []
    for i, number in enumerate(outputs):
        j = i ^ offset
        if exact[i] and original[i] != replay[i]:
            raise ValueError('Exact replay with changed number')
        eligible = exact[i] and exact[j] and original[i] is not None and original[j] is not None
        records.append(dict(
            eligible=eligible, unchanged=prefixes[i] == prefixes[j],
            aligned=len(prefixes[i]) == len(prefixes[j]), available=number is not None,
            different_sources=original[i] != original[j],
            changed=number is not None and replay[i] is not None and number != replay[i],
            follows=number is not None and number == original[j] and original[i] != original[j],
            correct=number == targets[i], donor_correct=number == targets[j]))

    def count(selected):
        return dict(n=len(selected), **{k: sum(x[k] for x in selected) for k in records[0]})

    matched = [x for x in records if x['eligible']]
    intervened = [x for x in matched if not x['unchanged']]
    return dict(all=count(records), paired=count(matched), changed_prefix=count(intervened),
                equal_length=count([x for x in intervened if x['aligned']]),
                identical_prefix=count([x for x in matched if x['unchanged']]))


def score(parent, root):
    from scripts import run_spora_receipt_streamed as runner

    tok = runner.audit.transformers.AutoTokenizer.from_pretrained(
        runner.audit.MODEL, local_files_only=True, trust_remote_code=False)
    result = pinned(root/'result.json', TRANSFER)
    plan = pinned(root/'plan.json', PROTOCOL)
    if (result['protocol']['plan'] != PROTOCOL or plan['parent'] != RESULT or
            plan['plan'] != PLAN or plan['arms'] != ARMS):
        raise ValueError('Mismatched transfer arm or parent')
    source = pinned(parent/'result.json', RESULT)
    samples = pinned(parent/'plan.json', PLAN)['rows']
    if samples != list(rows()):
        raise ValueError('Changed questions')

    def sequences(folder, files, names):
        return [seq for name in names for seq in pinned(
            folder/(name+'.json'), files[name])['sequences']]

    def numbers(bodies):
        return [answer(seq, tok, tok.eos_token_id) for seq in bodies]

    close, = tok.encode('</think>', add_special_tokens=False)
    raw = sequences(parent, source['files'], ('a', 'b'))
    prefixes, originals = zip(*(split_prefix(s, close, tok.eos_token_id) for s in raw))
    arms = {arm: sequences(root, result['files'], (arm+'-0', arm+'-8')) for arm in ARMS}
    exact = [x == y for x, y in zip(originals, arms['replay'], strict=True)]
    if exact != result['replay']:
        raise ValueError('Changed replay flags')
    initial, replay = numbers(originals), numbers(arms['replay'])
    targets = [r['expected'] for r in samples]
    summary = dict(exact=sum(exact), same_number=sum(
        a is not None and a == b for a, b in zip(initial, replay, strict=True)))
    for arm, offset in ARMS.items():
        if offset:
            summary[arm] = compare(prefixes, initial, replay, exact, numbers(arms[arm]), targets, offset)
    return summary


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('parent', type=Path)
    cli.add_argument('root', type=Path)
    print(json.dumps(score(**vars(cli.parse_args())), indent=2))
