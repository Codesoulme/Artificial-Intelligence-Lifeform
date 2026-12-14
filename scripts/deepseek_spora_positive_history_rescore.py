"""Rescore positive-target writes in prior isolated transaction records."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

from scripts.deepseek_spora_interleaved_natural_transaction import score_observation
from scripts.deepseek_spora_runtime_chat import sha

INPUTS = {
    'natural': ROOT / 'runs/deepseek-spora-fresh-natural-transaction-20261116/result.json',
    'relation': ROOT / 'runs/deepseek-spora-relation-subject-transaction-20261116/result.json',
    'homonym': ROOT / 'runs/deepseek-spora-homonym-transaction-20261117/result.json',
}
OUT = ROOT / 'runs/deepseek-spora-positive-history-rescore-20261117.json'


def rescore(rows):
    totals = {'cases': 0, 'correct_current_write': 0, 'incorrect_or_unverified_current_write': 0,
              'incorrect_or_unverified_history_recorded': 0, 'deferred': 0}
    details = []
    for row in rows:
        case = row['case']
        if case['index'] is None:
            continue
        score = score_observation(case, row['observed'])
        totals['cases'] += 1
        for key in ('correct_current_write', 'incorrect_or_unverified_current_write',
                    'incorrect_or_unverified_history_recorded'):
            totals[key] += int(score[key])
        totals['deferred'] += int(row['observed'].get('action') == 'defer')
        details.append({'group': case['group'], **score})
    return {'summary': totals, 'rows': details}


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    hashes = {name: sha(path) for name, path in INPUTS.items()}
    results = {name: rescore(json.loads(path.read_text(encoding='utf-8'))['rows'])
               for name, path in INPUTS.items()}
    if any(sha(path) != hashes[name] for name, path in INPUTS.items()):
        raise ValueError('Input changed')
    report = {'results': results, 'source_sha256': hashes,
              'limitations': ['Recorded positive targets only; earlier mislabeled homonym alias is excluded.',
                              'History_time indicates an event, not an independent verification of its content.',
                              'A nonmatching or missing prediction is incorrect or unverified, not necessarily proven contamination.',
                              'Small previously examined synthetic cases, no independent model execution.']}
    with OUT.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({name: data['summary'] for name, data in results.items()}, ensure_ascii=False))


if __name__ == '__main__':
    main()
