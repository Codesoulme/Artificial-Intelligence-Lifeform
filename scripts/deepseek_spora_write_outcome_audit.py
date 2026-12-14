"""Re-score recorded write transactions by known, unseen and unsupported inputs."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / 'runs/deepseek-spora-interleaved-natural-transaction-20261116/write.json'
GUARDED = ROOT / 'runs/deepseek-spora-guarded-natural-transaction-20261116/result.json'
OUT = ROOT / 'runs/deepseek-spora-write-outcome-audit-20261116.json'
UNKNOWN_TEXT = '小林子偏爱的饮料是咖啡。'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_pair(baseline, guarded):
    old, new = baseline['rows'], guarded['rows']
    if len(old) != len(new):
        raise ValueError('Case counts differ')
    rows = []
    for left, right in zip(old, new):
        if left['case'] != right['case']:
            raise ValueError('Case order or labels differ')
        case = left['case']
        if case['index'] is not None:
            group = 'known'
        elif case['text'] == UNKNOWN_TEXT:
            group = 'unseen_person'
        else:
            group = 'unsupported_statement'
        outcomes = {}
        for label, item in (('baseline', left), ('guarded', right)):
            observed = item['observed']
            wrote = bool(observed.get('result', {}).get('current_write', False))
            outcomes[label] = {'wrote': wrote, 'correct_write': bool(item['score'].get('correct_current_write', False)),
                               'snapshot_changed': item['before'] != item['after'],
                               'action': observed.get('action')}
        rows.append({'group': group, 'kind': case['kind'],
                     'text_sha256': hashlib.sha256(case['text'].encode('utf-8')).hexdigest(),
                     'outcomes': outcomes})
    if sum(row['group'] == 'unseen_person' for row in rows) != 1:
        raise ValueError('Expected the recorded unseen-person challenge exactly once')
    summary = {}
    for group in ('known', 'unseen_person', 'unsupported_statement'):
        subset = [row for row in rows if row['group'] == group]
        summary[group] = {'cases': len(subset)}
        for label in ('baseline', 'guarded'):
            summary[group][label] = {key: sum(row['outcomes'][label][key] for row in subset)
                                     for key in ('wrote', 'correct_write', 'snapshot_changed')}
    return summary, rows


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    paths = {'baseline': BASELINE, 'guarded': GUARDED}
    hashes = {name: digest(path) for name, path in paths.items()}
    data = {name: json.loads(path.read_text(encoding='utf-8')) for name, path in paths.items()}
    summary, rows = audit_pair(data['baseline'], data['guarded'])
    if any(digest(path) != hashes[name] for name, path in paths.items()):
        raise ValueError('Recorded results changed')
    result = {'summary': summary, 'rows': rows, 'source_sha256': hashes,
              'limitations': ['Retrospective regrouping of 13 previously examined cases, not a new experiment.',
                              'Only one unseen-person example; no real homonyms, aliases or non-person phrases.',
                              'Unsupported statements group combines negation, hypothesis, unseen value and multi-person.',
                              'Snapshots cover cursor and four current values, not every memory tensor.',
                              'No claim about real-world identity, privacy or authorization.']}
    with OUT.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
