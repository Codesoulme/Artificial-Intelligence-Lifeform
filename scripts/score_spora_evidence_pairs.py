"""Score observable arithmetic in the fixed synthetic run, not latent reasoning."""
import argparse
import json
from pathlib import Path
import re

from scripts.audit_spora_evidence_pairs import rows
from scripts.score_spora_receipt_sources import pinned


RESULT = '0a69daf1236a421445290d1f77b104385373bbc4b107f3bfafc2319e99c0e6da'
PLAN = 'a2ede428d172e6ba0884f658d23a597c0435e36db5532ceabf0495652890d61f'


def grade(row, parsed):
    complete = parsed['ended'] and parsed['status'] == 'observed'
    reason = parsed['reasoning'] or ''
    body = parsed['answer']
    boxed = re.findall(r'\\boxed\{(\d+)\}', body)
    number = int(boxed[0]) if complete and len(boxed) == 1 else None
    target = row['fixed'], row['relevant'], row['expected']
    clean = re.sub(r'\\text\{[^{}]*\}|[张个块]', '', body)
    addition = re.findall(r'(\d+)\s*\+\s*(\d+)\s*=\s*(\d+)', clean)
    spoken = re.findall(r'(\d+)[张个块]?加上(\d+)[张个块]?，?等于(\d+)', reason)
    sub = re.findall(r'(\d+)[张个块]?减去(\d+)[张个块]?，?等于(\d+)', reason)
    expected = [tuple(map(str, target))]
    return dict(number=number, correct=number == row['expected'], complete=complete,
                equation=complete and addition == expected, spoken=complete and spoken == expected,
                missing=not spoken and not sub, other_minus_fixed=any(
                    int(x) == row['distractor'] and int(y) == row['fixed'] for x, y, _ in sub))


def summarize(items, sequences):
    if len(items) != 16 or len(sequences) != 16:
        raise ValueError('Expected all four crosses')
    key = [(i, i+2) for i in range(16) if i % 4 < 2]
    noise = [(i, i+1) for i in range(0, 16, 2)]
    summary = {}
    for metric in ('complete', 'correct', 'equation', 'spoken', 'other_minus_fixed', 'missing'):
        flags = [item[metric] for item in items]
        summary[metric] = dict(total=sum(flags),
                               key_both=sum(flags[i] and flags[j] for i, j in key),
                               noise_both=sum(flags[i] and flags[j] for i, j in noise),
                               groups=sum(all(flags[i:i+4]) for i in range(0, 16, 4)))
    for name, pairs in (('key', key), ('noise', noise)):
        valid = [(i, j) for i, j in pairs if None not in (items[i]['number'], items[j]['number'])]
        summary[name] = dict(comparable=len(valid), changed=sum(
            items[i]['number'] != items[j]['number'] for i, j in valid),
            identical_sequences=sum(sequences[i] == sequences[j] for i, j in pairs))
    return summary


def score(root):
    from scripts import run_spora_receipt_streamed as runner
    from spora.generation_trace import split_output

    result, plan = pinned(root/'result.json', RESULT), pinned(root/'plan.json', PLAN)
    if result['protocol']['plan'] != PLAN or plan['rows'] != list(rows()):
        raise ValueError('Mismatched cases')
    tok = runner.audit.transformers.AutoTokenizer.from_pretrained(
        runner.audit.MODEL, local_files_only=True, trust_remote_code=False)
    sequences = []
    for name in ('a', 'b'):
        sequences.extend(pinned(root/(name+'.json'), result['files'][name])['sequences'])
    items = [grade(row, split_output(tok, seq, True))
             for row, seq in zip(rows(), sequences, strict=True)]
    return summarize(items, sequences)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    print(json.dumps(score(cli.parse_args().root), indent=2))
