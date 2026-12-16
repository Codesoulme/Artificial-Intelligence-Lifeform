"""Check completed sentences independently, including names beyond the roster."""
from collections import Counter, defaultdict
from pathlib import Path
import re

from tokenizers import Tokenizer

from scripts.check_spora_roster_corrections import pinned

ROOT = Path(__file__).resolve().parents[1]/'runs'
STUDY = ROOT/'research/spora-confirmation-views-v1-20261216'
PIN = '3841bc030f2105dff815e032e0539780dd6a8e285567ff4abb3a5c53342e5eda'


def classify(text, expected, names):
    # Restricted to the observed answer grammar. Retain unmatched text for review.
    clean = text.strip().removesuffix('。')
    value = re.sub(r'^(?:(?:当前|目前)确认单上的)?(?:包装|引导)负责人[是为]|^是|^目前，', '', clean)
    if value == expected:
        return 'correct'
    if value == '未确认':
        return 'unconfirmed'
    if value in names:
        return 'wrong_name'
    if '和' in value and set(value.split('和')) == set(names):
        return 'both'
    if re.fullmatch('[一-鿿]{2}', value):
        return 'other_value'
    return 'review'


def main():
    result = pinned(STUDY/'result.json', PIN)
    capture = pinned(STUDY/'capture.json', result['capture'])
    plan = pinned(STUDY/'plan.json', capture['plan'])
    folder = ROOT/'open-base-deepseek-r1-1.5b-ad9f0ae'
    pinned(folder/'tokenizer.json', plan['files']['tokenizer.json'])
    tok = Tokenizer.from_file(str(folder/'tokenizer.json'))
    texts = [tok.decode(t) for t in capture['tokens']]
    groups = defaultdict(dict)
    for row in plan['rows']:
        for arm, idx in zip(('full','roster','only'), row['inputs'], strict=True):
            prompt = tok.decode(plan['inputs'][idx])
            answer = prompt.split('确认单：')[1].split('负责人为')[1].split('。')[0]
            if answer != row['target']:
                raise ValueError('Target mismatch')
            label = classify(texts[idx], answer, row['names'])
            group = groups[arm, answer=='未确认']
            if idx not in group and label in ('other_value', 'review'):
                print(idx, label, texts[idx].strip())
            group[idx] = label
    if sum(map(len, groups.values())) != 162:
        raise ValueError('Incomplete totals')
    for group, values in groups.items():
        print(group, Counter(values.values()))


if __name__ == '__main__':
    main()
