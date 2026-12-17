"""Commit complete matched groups, never partial probabilities or model state."""
import json
from pathlib import Path

from scripts import history_site_ablation as sites


def preflight():
    checks = sites.history_preflight
    sample = checks.snapshot()
    limits = dict(physical_free=4096, commit_free=checks.IMPORT_MIN, disk_free=2048)
    failed = [k for k, floor in limits.items() if sample[k] < floor * checks.MIB]
    if failed:
        raise RuntimeError('Stopped before importing torch: ' + ', '.join(failed))


def collect(output, meta, labels, arms, modes, resume, start):
    progress = Path(str(output) + '.partial')
    if output.exists() or progress.exists() != resume:
        raise ValueError('Check output and resume paths')
    order = tuple(labels)[::-1 if meta['reverse'] else 1]
    protocol = sites.signature([meta, order, tuple(arms), modes])
    rows = {}
    if resume:
        saved = json.loads(progress.read_bytes())
        state = saved['state']
        rows = state['rows']
        if (saved['digest'] != sites.signature(state) or state['protocol'] != protocol
                or tuple(rows) != order[:len(rows)]):
            raise ValueError('Invalid or incompatible split checkpoint')
    # Load weights only when a whole matched group remains to run.
    run = None
    for label in order:
        completed = label in rows
        if not completed:
            if run is None:
                run = start()
            rows[label] = run(label)
        group = rows[label]
        if set(group) != set(arms) or any(set(pair) != set(modes) for pair in group.values()):
            raise ValueError('Incomplete split checkpoint group')
        if not completed:
            sites.save_progress(progress, dict(protocol=protocol, rows=rows))
            print('saved', label, flush=True)
    sites.publish_result(output, progress, dict(meta, rows=rows))
    return rows
