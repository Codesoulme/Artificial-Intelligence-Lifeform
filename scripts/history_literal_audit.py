"""Post-hoc literal diagnostics for three frozen pairs. Never rescore or emit text."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from scripts.history_boundary_audit import classify_text, pinned_tokenizer, truncation_stage
from scripts.history_site_ablation import ARCHIVES
from spora.value_vocabulary import VALUE_WORDS, value_word


ROOT = Path(__file__).resolve().parents[1] / 'runs/research'
PINS = {
    'intervention': ARCHIVES[:2],
    'crossed': ARCHIVES[2:],
    'holdout': (
        '3223c03626ed9cdc5e697775fe3f4ef1e731b6ff799d7aaa8c6b1e01990948e3',
        '230281c23abd5d904dd3ba8283e91cac944d74ccb2eb72f14c10382432a4c933',
    ),
}


def paired_rows(name):
    data = [(ROOT / f'history-{name}-20261217-{order}.json').read_bytes()
            for order in ('a', 'b')]
    if tuple(sha256(d).hexdigest() for d in data) != PINS[name]:
        raise ValueError('Archive mismatch')
    a, b = map(json.loads, data)
    if (a['reverse'] is not False or b['reverse'] is not True
            or not a['limit'] == b['limit'] == 96
            or len(a['rows']) != 16 or a['rows'] != b['rows']):
        raise ValueError('Unmatched pair')
    return a['rows']


def summarize(rows, tok, eos):
    totals = Counter()
    groups = {}
    for row in rows:
        ids = row['tokens']
        if (not ids or len(ids) != row['steps'] or len(ids) > 96 or eos in ids[:-1]
                or (ids[-1] != eos and len(ids) != 96)):
            raise ValueError('Inconsistent stop')
        finished = ids[-1] == eos
        content = ids[:-1] if finished else ids
        text = tok.decode(content, skip_special_tokens=False)
        status = classify_text(text, row['question']) if finished else 'truncated'
        if status != row['status']:
            raise ValueError('Inconsistent label')
        word = value_word(row['expected'])
        if status in VALUE_WORDS:
            totals['correct' if status == word else 'wrong'] += 1
            continue
        totals[status] += 1
        stage = truncation_stage(tok, content)
        counts = groups.setdefault(f'{status}:{stage}', Counter())
        words = {w for w in VALUE_WORDS if w in text}
        counts['rows'] += 1
        counts['any_literal'] += bool(words)
        if word in words:
            counts['target:' + word] += 1
            counts['target_with_other'] += len(words) > 1
            counts['target_memory_off'] += row['arm'] == 'off'
        if stage == 'body_started':
            body = text.partition('</think>')[2].strip()
            counts['target_in_body'] += word in body
            counts['question_in_body'] += row['question'] in body
    return dict(totals=totals, diagnostics=groups)


if __name__ == '__main__':
    tokenizer, stop = pinned_tokenizer()
    print(json.dumps({name: summarize(paired_rows(name), tokenizer, stop) for name in PINS},
                     ensure_ascii=False, indent=2))
