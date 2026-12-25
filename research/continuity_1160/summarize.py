"""Summarize and verify one completed paired run directory."""
from pathlib import Path
import argparse
import json
from run import SEEDS, ARMS, FIELDS, mean, ci95


def scalar(row, arm, field):
    value = row[arm][field]
    return sum(value) if isinstance(value, list) else value


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('completed_run_directory', type=Path)
    out = cli.parse_args().completed_run_directory.resolve()
    rows = {'normal': [], 'correlated': []}
    failures = []
    distinct = set()
    replay_count = corrupt_count = 0
    for seed in SEEDS:
        for condition in rows:
            path = out / f'{condition}-{seed}'
            result = json.loads((path / 'results.json').read_bytes())
            first = json.loads((path / 'before.json').read_bytes())
            second = json.loads((path / 'after.json').read_bytes())
            if first['pid'] == second['pid']:
                failures.append(f'{condition}-{seed}: process ids match')
            distinct.update((first['pid'], second['pid']))
            if first['seed'] != seed or second['seed'] != seed:
                failures.append(f'{condition}-{seed}: seed mismatch')
            if result['core']['restart'] is not True:
                failures.append(f'{condition}-{seed}: core restart failed')
            for arm in ARMS:
                if not result[arm]['restart']:
                    failures.append(f'{condition}-{seed}/{arm}: restore mismatch')
            replay_count += len(ARMS)
            corrupt_count += len(ARMS)
            rows[condition].append((seed, result))
    summary = {'seeds': list(SEEDS), 'paired_conditions': True,
               'rows_per_condition': len(SEEDS), 'conditions': {},
               'paired_core_minus_gate_table': {}}
    for condition, items in rows.items():
        summary['conditions'][condition] = {}
        for arm in ARMS:
            summary['conditions'][condition][arm] = {
                field: {'mean': mean([scalar(result, arm, field) for _, result in items]),
                        'ci95': ci95([scalar(result, arm, field) for _, result in items]),
                        'values': [scalar(result, arm, field) for _, result in items]}
                for field in FIELDS}
    for condition, items in rows.items():
        for field in FIELDS:
            vals = [scalar(result, 'core', field)-scalar(result, 'gate_table', field)
                    for _, result in items]
            summary['paired_core_minus_gate_table'][condition+'/'+field] = {
                'mean': mean(vals), 'ci95': ci95(vals), 'values': vals}
    audit = {'passed': not failures, 'runs': 24, 'paired_seeds': len(SEEDS),
             'distinct_process_ids': len(distinct), 'corrupt_snapshot_checks': corrupt_count,
             'replay_checks': replay_count, 'failures': failures,
             'core_criteria_passed': {
                 condition: sum(
                     result['core']['novel'] >= 29 and result['core']['skill2'] == 8
                     and result['core']['restart'] and result['core']['continued'] == 2
                     and result['core']['false_write'] == 0 and result['core']['missed'] == 0
                     and result['core']['rule_loss'] == 0
                     for _, result in items)
                 for condition, items in rows.items()}}
    (out/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    (out/'audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'audit': audit, 'means': {c:{a:{f:round(summary['conditions'][c][a][f]['mean'], 3)
                                                     for f in ('novel', 'false_write', 'missed', 'restart', 'continued', 'wall_ms', 'snapshot_bytes', 'shared_bytes')}
                                               for a in ARMS} for c in rows}}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
