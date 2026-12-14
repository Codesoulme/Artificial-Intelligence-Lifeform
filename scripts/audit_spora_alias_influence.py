"""Diagnostic only: refit after omitting each feedback receipt and each revoked subset."""

from itertools import combinations
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import audit_spora_scoped_alias as audit
from scripts.run_spora_revision_pairs import file_sha256, read, save
import torch


def run(root):
    initial, recall, final = [read(root / name) for name in ('initial.json', 'recalled.json', 'verified.json')]
    if (initial['inputs'] != audit.bindings() or recall['parent'] != file_sha256(root / 'initial.json')
            or final['parent'] != file_sha256(root / 'recalled.json')
            or recall['filtered'] != file_sha256(root / 'filtered.pt')):
        raise ValueError('Experiment changed')
    log = audit.verify_ledger_segments(initial['segments'] + [recall['segment'], final['post_checks']], root)
    trace = audit.ScopedAliasTrace.replay(log['events'])
    old, fresh = audit.partitions()
    rows = {g: old[g] for g in ('feedback1', 'feedback2', 'regression', 'transfer')} | fresh
    matrices = {}
    for group, cases in rows.items():
        if group in fresh:
            path = root / (group + '.pt')
            if file_sha256(path) != initial['features'][group]:
                raise ValueError('Feature drift')
            matrices[group] = torch.load(path, map_location='cpu', weights_only=True)
        else:
            matrices[group] = audit.learning.tensor(group, cases)
    heads = torch.load(audit.learning.HEAD, map_location='cpu', weights_only=True)
    support = dict(audit.support(old))
    full = set(support)
    removed = sorted(full - audit.active_support(trace, old))
    if removed != recall['removed'] or len(removed) != 4:
        raise ValueError('Wrong revoked subset')
    def evaluate(drop):
        packet = audit.fit(old, heads, full - set(drop))
        if list(drop) == removed:
            audit.check_equal(packet, torch.load(root / 'filtered.pt', map_location='cpu', weights_only=True))
        return {g: audit.predict(cases, matrices[g], heads, packet) for g, cases in rows.items()}

    baseline = evaluate(())
    trials = [(k,) for k in support]
    for size in range(2, len(removed) + 1):
        trials.extend(combinations(removed, size))
    results = []
    for drop in trials:
        changed = []
        fields = {support[key][0] for key in drop}
        for g, predictions in evaluate(drop).items():
            for i, (row, before, after) in enumerate(zip(rows[g], baseline[g], predictions, strict=True)):
                if row[0] not in fields and before != after:
                    raise ValueError('Cross-field interference')
                if before['decision'] != after['decision']:
                    changed.append(dict(group=g, index=i, case=row, before=before, after=after))
        results.append({'removed': drop, 'flips': changed})
        print(drop, [(x['group'], x['index']) for x in changed])
    save(root / 'influence.json', {'synthetic': True, 'publishable': False, 'source': file_sha256(root / 'verified.json'),
         'script': file_sha256(__file__), 'events': log['next_version'], 'support': support, 'trials': results})


if __name__ == '__main__':
    torch.set_num_threads(2)
    run(Path(sys.argv[1]).resolve())
