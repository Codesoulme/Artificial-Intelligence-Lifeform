"""Post-exposure diagnostic: does pulling correct margins toward the median reverse a decision?"""

from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import audit_spora_edit_transfer as transfer
from scripts.run_spora_revision_pairs import file_sha256, read, save
import torch


audit = transfer.audit
edits = audit.edits
RESULT = '0eb0d48d9fb698c927a99738586069351fc30e78abb62f3ab5afab58f2274a7e'


def margin_trials(heads, pairs, scales):
    """Keep scope and contexts fixed. All scales come from support or old development anchors."""
    groups = defaultdict(list)
    for pair in pairs:
        key = edits.edit_key(pair.field, pair.before, pair.after)
        if key:
            groups[key].append(pair)
    variants = {name: {} for name in ('clipped', 'pa_local', 'pa_anchor')}
    for key, rows in groups.items():
        head = heads[key[0]]
        x = torch.stack([edits._context(head, row.feature) for row in rows])
        y = torch.tensor([1. if row.label == 'change' else -1. for row in rows])
        base = torch.tensor([edits.adapted_margin(head, row.feature) for row in rows])
        scale = base.abs().median().clamp_min(1e-6)
        attributes = {'sources': [p.receipt for p in rows],
                      'vote': 'change' if y.min() > 0 else 'alias' if y.max() < 0 else None}
        correction = y * (scale - y * base).clamp_min(0.)
        bank = edits.encode_associations(x, correction[:, None], ridge=.1)
        variants['clipped'][key] = dict(attributes, keys=bank.keys, values=bank.values)
        for name, goal in [('pa_local', scale), ('pa_anchor', scales[key[0]])]:
            weights = torch.zeros_like(y)
            for i, query in enumerate(x):
                current = base[i] + (x[:i] @ query) @ weights[:i]
                loss = (goal - y[i] * current).clamp_min(0.)
                weights[i] = y[i] * loss / (query @ query)
            variants[name][key] = dict(attributes, keys=x, values=weights[:, None])
    return variants


def run(root):
    if (file_sha256(root / 'result.json') != RESULT or
            file_sha256(transfer.SOURCE / 'manifest.json') != transfer.PIN):
        raise ValueError('Changed frozen inputs')
    result = read(root / 'result.json')
    inputs, old, dev, heads, pairs, shared = audit.sources()
    if (inputs != read(transfer.SOURCE / 'manifest.json')['inputs'] or file_sha256(root / 'features.json') != result['features']
            or file_sha256(root / 'predictions.json') != result['predictions']):
        raise ValueError('Transfer sources changed')
    features = read(root / 'features.json')
    if file_sha256(transfer.DATA) != features['inputs']['data']:
        raise ValueError('Test values changed')
    anchors = audit.learn.tensor('anchor', old['anchor'])
    scales = {field: torch.tensor([abs(edits.adapted_margin(heads[field], x))
              for row, x in zip(old['anchor'], anchors, strict=True) if row[0] == field]).median()
              for field in heads}
    variants = margin_trials(heads, pairs, scales)
    variants['original'] = edits.fit_local(heads, pairs)
    groups, matrices = audit.old_data(old, dev)
    fresh = transfer.fresh_rows(old, dev, read(transfer.DATA))
    for key, digest in features['sha256'].items():
        path = root / f'{key}.pt'
        if file_sha256(path) != digest:
            raise ValueError('Changed features')
        groups[key] = fresh[key.split('-')[0]]
        matrices[key] = audit.load(path)
    recorded = read(root / 'predictions.json')
    scores, flips = {}, []
    for g, rows in groups.items():
        base = audit.scope.predict(rows, matrices[g], heads, {})
        scores[g] = {}
        for name, packet in variants.items():
            answers = [edits.local_read(packet, heads, field, a, b, x)
                       for (field, a, b, _), x in zip(rows, matrices[g], strict=True)]
            if name == 'original' and g in recorded and answers != recorded[g]['local']:
                raise ValueError('Cannot reproduce observed behavior')
            scores[g][name] = audit.learn.metrics(rows, base, answers)
            for i, (prior, answer) in enumerate(zip(base, answers, strict=True)):
                if answer['sources'] and answer['decision'] != prior['decision']:
                    flips.append(dict(group=g, index=i, method=name, case=rows[i], before=prior, after=answer))
                if (name.startswith('pa_') and answer['vote'] == prior['decision']
                        and answer['sources'] and packet[edits.edit_key(*rows[i][:3])]['vote']
                        and answer['decision'] != prior['decision']):
                    raise ValueError('Unanimous feedback inverted a correct-direction decision')
        print(g, {k: (v['correct'], v['lost']) for k, v in scores[g].items()})
    save(root / 'margin-diagnostic.json', dict(source=RESULT, script=file_sha256(__file__),
         scales={k: float(x) for k, x in scales.items()}, scores=scores, flips=flips,
         diagnostic_only=True, synthetic=True, publishable=False))


if __name__ == '__main__':
    torch.set_num_threads(2)
    run(Path(sys.argv[1]).resolve())
