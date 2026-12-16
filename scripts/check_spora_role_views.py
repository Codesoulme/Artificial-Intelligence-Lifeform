"""Rebuild answers and paired scores from decoded records independently of the generator."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT/'runs/open-base-deepseek-r1-1.5b-ad9f0ae/tokenizer.json'


def checked(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f'Digest mismatch for {path.name}')
    return data


def parse(text):
    title, roster, *lines, question = text.splitlines()
    names = re.fullmatch(r'名单：(.)和(.)。', roster).groups()
    target = re.fullmatch(r'根据这份分工表，负责(.+)的人是', question)[1]
    jobs = [re.fullmatch(r'(.+)负责人：(.+)。', line).groups() for line in lines]
    fields = dict(jobs)
    if len(fields) != len(lines) or names[0] == names[1]:
        raise ValueError('Ambiguous record')
    value = fields.pop(target)
    truth = {'名单第1位': names[0], '名单第2位': names[1]}.get(value, value)
    if truth not in names:
        raise ValueError('Unresolved value')
    return title, names, target, jobs, value, truth


def rename_control(scores):
    counts = defaultdict(Counter)
    for text, values in scores.items():
        _, names, _, jobs, word, truth = parse(text)
        a, b = names
        swapped = text.translate(str.maketrans({a:b, b:a}))
        inverse = scores[swapped]
        raw = values[a] - values[b]
        combined = raw + (inverse[b] - inverse[a])
        if raw == 0 or combined == 0:
            raise ValueError('Tie in the sealed comparison')
        original = (a if raw > 0 else b) == truth
        calibrated = (a if combined > 0 else b) == truth
        arm = 'select' if len(jobs) == 1 else 'mask' if '略' in text else 'full'
        counts['direct' if word in names else 'relative', arm].update(
            n=1, before=original, after=calibrated, lost=original and not calibrated,
            gained=calibrated and not original)
    return counts


def check(root, pin):
    tok = Tokenizer.from_str(checked(TOKENIZER, '88145e3c3249adc2546ede277e9819d6e405e19072456e4b521cbc724bd60773').decode())
    saved = json.loads(checked(root/'result.json', pin))
    plan = json.loads(checked(root/'plan.json', saved['plan']))
    records, by_text = [], {}
    for ids, ends, row in zip(plan['inputs'], plan['endings'], saved['rows'], strict=True):
        text = tok.decode(ids)
        record = parse(text)
        options = [tok.decode(end).removesuffix('。') for end in ends]
        if set(options) != set(record[1]):
            raise ValueError('Roster mismatch')
        scores = {w:sum(logs) for w,logs in zip(options, row['logs'], strict=True)}
        by_text[text] = scores
        best = max(scores, key=scores.get) if len(set(scores.values())) == 2 else None
        tokens = row['tokens']
        text = tok.decode(tokens, skip_special_tokens=False)
        eos = tokens[-1] == plan['eos']
        if eos:
            text = tok.decode(tokens[:-1], skip_special_tokens=False)
        ended = eos or bool(re.search('[。！？!?\n]', text))
        short = ended and bool(re.fullmatch(r'\s*'+re.escape(record[-1])+r'。?\s*', text))
        records.append((record, best, short))
    groups = defaultdict(dict)
    for indices in plan['mapping']:
        title, names, target, jobs, value, truth = records[indices[0]][0]
        pos = [role for role,_ in jobs].index(target)
        extra, other = jobs[1-pos]
        if other not in names:
            raise ValueError('Unexpected distractor')
        masked = jobs.copy()
        masked[1-pos] = (extra, '略')
        mode = 'direct' if value in names else 'relative'
        for i, arm, expected in zip(indices, ('full','mask','select'), (jobs,masked,[jobs[pos]]), strict=True):
            record, choice, short = records[i]
            if record != (title, names, target, expected, value, truth):
                raise ValueError('Changed query or evidence')
            key = title, target, tuple(sorted(names)), pos, other, value, names
            for order in ('all', ('target_first','other_first')[pos]):
                groups[f'{mode}_{arm}_{order}'][key] = (i, choice==truth, short, choice==other, truth!=other)
    if len(records) != 672 or len(by_text) != 672 or len(groups) != 18 or set(groups) != set(saved['summary']):
        raise ValueError('Incomplete study')
    for name, group in groups.items():
        rows = list(group.values())
        stats = dict(unique=len({r[0] for r in rows}), n=len(rows), copied=sum(r[3] for r in rows),
                     conflict_correct=sum(r[1] and r[4] for r in rows))
        for col, label in enumerate(('correct', 'short'), 1):
            stats[label] = sum(r[col] for r in rows)
            for width, suffix in ((1, '_pairs'), (2, '_four')):
                buckets = defaultdict(list)
                for k,v in group.items():
                    buckets[k[:-width]].append(v[col])
                if any(len(v) != 2**width for v in buckets.values()):
                    raise ValueError('Incomplete comparison')
                stats[label+suffix] = sum(all(v) for v in buckets.values())
        if any(saved['summary'][name][key] != value for key,value in stats.items()):
            raise ValueError(f'Score mismatch for {name}')
        if name.endswith('_all'):
            print(name, stats)
    for group, counts in rename_control(by_text).items():
        print(group, dict(counts))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('pin')
    args = parser.parse_args()
    check(args.root, args.pin)
