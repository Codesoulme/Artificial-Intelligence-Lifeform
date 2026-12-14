"""Retrospectively rescore prior NIL transactions including history changes."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

from scripts.deepseek_spora_interleaved_natural_transaction import score_observation
from scripts.deepseek_spora_runtime_chat import sha

OUT = ROOT / 'runs/deepseek-spora-history-contamination-rescore-20261116.json'
INPUTS = {
    'baseline': ROOT / 'runs/deepseek-spora-nil-write-audit-20261116/result.json',
    'name_guard': ROOT / 'runs/deepseek-spora-nil-guarded-audit-20261116/result.json',
    'combined': ROOT / 'runs/deepseek-spora-subject-guard-transaction-20261116/result.json',
}


def rescore(records):
    if not records:
        raise ValueError('No transaction records')
    result = {}
    for row in records:
        case = row['case']
        if case['index'] is not None:
            continue
        group = case['group']
        score = score_observation(case, row['observed'])
        before, after = row['before']['cursor'], row['after']['cursor']
        if type(before) is not int or type(after) is not int or after < before:
            raise ValueError('Invalid cursor values')
        file_changed = row.get('file_changed')
        if type(file_changed) is not bool:
            raise ValueError('Missing persisted-file comparison')
        summary = result.setdefault(group, {'cases': 0, 'false_current_writes': 0,
                                             'false_history_recorded': 0, 'cursor_changed': 0,
                                             'file_changed': 0, 'deferred': 0})
        summary['cases'] += 1
        summary['false_current_writes'] += int(score['false_current_write'])
        summary['false_history_recorded'] += int(score['false_history_recorded'])
        summary['cursor_changed'] += int(before != after)
        summary['file_changed'] += int(file_changed)
        summary['deferred'] += int(score['deferred'])
    return result


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    hashes = {name: sha(path) for name, path in INPUTS.items()}
    data = {name: json.loads(path.read_text(encoding='utf-8')) for name, path in INPUTS.items()}
    cases = [row['case'] for row in data['baseline']['rows']]
    if any([row['case'] for row in data[name]['rows']] != cases for name in ('name_guard', 'combined')):
        raise ValueError('Input cases differ')
    original_hashes = data['baseline']['source_sha256']
    for name in ('name_guard', 'combined'):
        if any(data[name]['source_sha256'].get(key) != digest for key, digest in original_hashes.items()):
            raise ValueError('Model source differs across records')
    results = {name: rescore(item['rows']) for name, item in data.items()}
    if any(sha(path) != hashes[name] for name, path in INPUTS.items()):
        raise ValueError('Input records changed')
    report = {'results': results, 'source_sha256': hashes,
              'limitations': ['Retrospective scoring; no new model run or independent test.',
                              'Sequential states differ across the three runs.',
                              'History-time metadata is evidence of a recorded event, not full history correctness.',
                              'File checksum changes do not identify which contents changed.',
                              'Small authored cases, no broad error-rate estimate.']}
    with OUT.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(results, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
