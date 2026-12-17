"""Commit paired first steps and keep synthetic score vectors in a local sidecar."""
from array import array
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from scripts import history_site_ablation as sites


def preflight():
    checks = sites.history_preflight
    sample = checks.snapshot()
    limits = dict(physical_free=4096, commit_free=checks.IMPORT_MIN, disk_free=2048)
    failed = [k for k, floor in limits.items() if sample[k] < floor * checks.MIB]
    if failed:
        raise RuntimeError('Stopped before importing torch: ' + ', '.join(failed))


def score_bytes(output, digest, data=None):
    if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError('Invalid score digest')
    folder = Path(str(output) + '.scores')
    path = folder / (digest + '.f32')
    size = 151936 * 4
    if data is not None:
        if len(data) != size or sha256(data).hexdigest() != digest:
            raise ValueError('Score vector differs from observed logits')
        folder.mkdir(exist_ok=True)
        if not path.exists():
            tmp = NamedTemporaryFile(dir=folder, delete=False)
            try:
                with tmp:
                    tmp.write(data)
                    tmp.flush()
                    os.fsync(tmp.fileno())
                os.link(tmp.name, path)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
    with path.open('rb') as stream:
        raw = stream.read(size + 1)
    if len(raw) != size or sha256(raw).hexdigest() != digest:
        raise ValueError('Damaged score vector')
    return raw


def verify_scores(output, rows):
    # Recompute with scalar exp and compensated sums, independently of torch.softmax.
    def distribution(trace):
        scores = array('f', score_bytes(output, trace['logits']))
        peak = max(scores)
        if not all(map(math.isfinite, scores)) or trace['tokens'] != [scores.index(peak)]:
            raise ValueError('Stored scores disagree with greedy choice')
        weights = array('d', (math.exp(x - peak) for x in scores))
        total = math.fsum(weights)
        return array('d', (w / total for w in weights))

    for group in rows.values():
        for mode, original in group['baseline'].items():
            baseline = distribution(original)
            for arm, pair in group.items():
                trace = pair[mode]
                current = baseline if arm == 'baseline' else distribution(trace)
                tv = math.fsum(abs(x-y) for x, y in zip(baseline, current, strict=True)) / 2
                if not math.isclose(tv, trace['tv'], rel_tol=0., abs_tol=1e-12):
                    raise ValueError('Stored scores disagree with distribution distance')


def collect(output, meta, labels, arms, modes, resume, start, finish=None):
    progress = Path(str(output) + '.partial')
    if output.exists() or progress.exists() != resume:
        raise ValueError('Check output and resume paths')
    stride = -1 if meta['reverse'] else 1
    order = [(label, arm) for label in tuple(labels)[::stride] for arm in tuple(arms)[::stride]]
    protocol = sites.signature([meta, order, modes])
    rows = {}
    if resume:
        saved = json.loads(progress.read_bytes())
        state = saved['state']
        rows = state['rows']
        completed = [(label, arm) for label, group in rows.items() for arm in group]
        if (saved['digest'] != sites.signature(state) or state['protocol'] != protocol
                or not all(rows.values()) or completed != order[:len(completed)]):
            raise ValueError('Invalid or incompatible split checkpoint')
        # The checkpoint commits references, not the separate score files.
        checked = set()
        for label, arm in completed:
            pair = rows[label][arm]
            if set(pair) != set(modes):
                raise ValueError('Incomplete split checkpoint pair')
            for trace in pair.values():
                digest = trace['logits']
                if digest not in checked:
                    score_bytes(output, digest)
                    checked.add(digest)
    # A condition is atomic: never reuse just one of the two reader modes.
    run = None
    for label, arm in order:
        group = rows.setdefault(label, {})
        saved_pair = arm in group
        if not saved_pair:
            if run is None:
                run = start()
            group[arm] = run(label, arm)
            if set(group[arm]) != set(modes):
                raise ValueError('Incomplete split checkpoint pair')
            sites.save_progress(progress, dict(protocol=protocol, rows=rows))
            print('saved', label, arm, flush=True)
    if finish is not None:
        finish(rows)
    sites.publish_result(output, progress, dict(meta, rows=rows))
    return rows
