"""Check both orders and score only the completed answer, offline."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from scripts import history_split_answers as experiment
from scripts.history_boundary_audit import pinned_tokenizer, VALUE_WORDS


LABELS = ('group-0-reverse', 'group-2-forward', 'group-2-reverse', 'group-3-forward')
ARMS = ('baseline', 'target', 'later', 'peer')
MODES = ('raw', 'split')
QUESTION = '第41条记录中提到的饮品是什么？'
MANIFEST = '1208e5c3dd601818a979c1f568e0d137ac3e79bacb5a78010cc2cba12cde74e3'
CPU_PIN = 'a47df6cec0e4d0cba03fd5c6c7db154bc024eacd9009596b601cc2fcb3f91e64'


def grade(tokens, tok, eos, expected):
    if (not 1 <= len(tokens) <= 96 or any(type(t) is not int or not 0 <= t < 151936 for t in tokens)
            or eos in tokens[:-1] or (tokens[-1] != eos and len(tokens) != 96)):
        raise ValueError('Invalid stop or token')
    if tokens[-1] != eos:
        return 'truncated'
    text = tok.decode(tokens[:-1], skip_special_tokens=False)
    if text.count('</think>') != 1:
        return 'unresolved'
    answer = text.partition('</think>')[2].strip().rstrip('。！.!')
    for word in VALUE_WORDS:
        if answer in (word, QUESTION.removesuffix('什么？') + word):
            return 'correct' if word == expected else 'wrong'
    return 'unresolved'


def verified_pairs(a, b):
    by_direction = []
    for reverse, data in enumerate((a, b)):
        if (data['reverse'] is not bool(reverse) or data['question'] != QUESTION or data['limit'] != 96
                or data['manifest'] != MANIFEST or data['source'] != sha256(Path(experiment.__file__).read_bytes()).hexdigest()):
            raise ValueError('Unexpected collection protocol')
        order = -1 if reverse else 1
        plan = [(label, arm) for label in LABELS[::order] for arm in ARMS[::order]]
        pairs = {}
        for (label, arm), item in zip(plan, data['pairs'], strict=True):
            rows = item['rows']
            if (item['mask'], item['start']) != (label, arm) or tuple(rows) != MODES[::order]:
                raise ValueError('Unexpected collection order')
            for mode, trace in rows.items():
                if (trace['prompt'] != data['prompt'] or trace['steps'] != len(trace['tokens'])
                        or len(trace['sites']) != 2 or any(s['norm'] <= 0 for s in trace['sites'])):
                    raise ValueError('Invalid prompt, steps or reader')
                experiment.validate_reads(trace['reads'], min(trace['steps'], 2), 16, mode)
            for x, y in zip(rows['raw']['reads'], rows['split']['reads']):
                if x[:3] != y[:3]:
                    raise ValueError('Different native read')
            for x, y in zip(rows['raw']['sites'], rows['split']['sites'], strict=True):
                if any(x[k] != y[k] for k in ('address', 'bank', 'read')):
                    raise ValueError('Different page or address')
            pairs[label, arm] = rows
        by_direction.append(pairs)
    if a != dict(b, reverse=False, pairs=a['pairs']) or by_direction[0] != by_direction[1]:
        raise ValueError('Order-dependent result')
    return by_direction[0]


def summary(pairs, tok, eos):
    result = {}
    for mode in MODES:
        counts, outcomes = Counter(), {}
        for (label, arm), rows in pairs.items():
            trace = rows[mode]
            expected = '豆浆' if arm == 'target' else '茶'
            outcome = grade(trace['tokens'], tok, eos, expected)
            outcomes[label, arm] = outcome
            counts[outcome] += 1
            baseline = pairs[label, 'baseline'][mode]['tokens']
            if arm != 'baseline':
                kind = 'target' if arm == 'target' else 'irrelevant'
                counts[kind + '_sequence_changes'] += trace['tokens'] != baseline
                counts[kind + '_first_changes'] += trace['tokens'][0] != baseline[0]
        counts['both_correct'] = sum(all(outcomes[label, arm] == 'correct' for arm in ARMS[:2])
                                     for label in LABELS)
        result[mode] = dict(counts=counts, outcomes={k: [outcomes[k, a] for a in ARMS] for k in LABELS})
    return result


def check_cpu(pairs, meta, cpu):
    if any(cpu[k] != meta[k] for k in ('base', 'pins', 'question', 'manifest', 'code')):
        raise ValueError('Different weights or source protocol')
    for (label, arm), rows in pairs.items():
        for mode, row in rows.items():
            reference = cpu['rows'][label][arm][mode]
            if row['prompt'] != reference['prompt']:
                raise ValueError('Prompt changed')
            for i, (actual, saved) in enumerate(zip(row['sites'], reference['sites'], strict=True)):
                if (actual['address'] != saved['address'] or actual['bank'] != saved['bank']
                        or (mode == 'split' and row['reads'][i][3] != saved['used'])):
                    raise ValueError('Changed page, address or corrected input')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('archives', type=Path, nargs=2)
    opts = parser.parse_args()
    a, b = (json.loads(path.read_bytes()) for path in opts.archives)
    pairs = verified_pairs(a, b)
    cpu = (Path(__file__).resolve().parents[1] / 'runs/research/history-split-step-compact-20261218-a.json').read_bytes()
    if sha256(cpu).hexdigest() != CPU_PIN:
        raise ValueError('CPU reference changed')
    check_cpu(pairs, a, json.loads(cpu))
    print(json.dumps(summary(pairs, *pinned_tokenizer()), sort_keys=True))


if __name__ == '__main__':
    main()
