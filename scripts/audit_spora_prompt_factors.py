"""Separate prompt effects from classification quality; no fitting on transfer inputs."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import extract_spora_prompt_factors as source
from scripts.run_spora_revision_pairs import read, save, file_sha256
from spora import research_prompt_alignment as alignment
from spora.language_training import atomic_save
import torch


audit = source.audit
methods = ('parent', 'local', 'center', 'center_local', 'refit', 'precedent')


def matrix(root, manifest, group, style, rows):
    fixed = source.upstream(group, style, rows)
    if fixed is not None:
        return fixed
    key = group + '-' + style
    path = root / (key + '.pt')
    if file_sha256(path) != manifest['hashes'][key]:
        raise ValueError('Changed features')
    return source.validate(audit.load(path), len(rows))


def fit(rows, anchors):
    if len(rows) != 24 or set(anchors) != set(source.STYLES):
        raise ValueError('Only the prior development anchors are eligible')
    shifts, refit = {}, {}
    for style, x in anchors.items():
        shifts[style], refit[style] = {}, {}
        for field in audit.learn.FIELDS:
            idx = [i for i, row in enumerate(rows) if row[0] == field]
            if len(idx) != 12:
                raise ValueError('Missing anchor field')
            shifts[style][field] = alignment.translation(anchors['000'][idx], x[idx])
            refit[style][field] = source.probe.fit([(rows[i][-1], x[i]) for i in idx])
    return {'shifts': shifts, 'refit': refit}


def evaluate(rows, x, style, model, heads, packet):
    plain = audit.scope.predict(rows, x, heads, {})
    adjusted = torch.stack([alignment.align(v, model['shifts'][style][row[0]])
                            for row, v in zip(rows, x, strict=True)])
    local = [audit.edits.local_read(packet, heads, *row[:3], v) for row, v in zip(rows, x, strict=True)]
    centered = [audit.edits.local_read(packet, heads, *row[:3], v) for row, v in zip(rows, adjusted, strict=True)]
    return dict(parent=plain, local=local, center=audit.scope.predict(rows, adjusted, heads, {}),
                center_local=centered, refit=audit.scope.predict(rows, x, model['refit'][style], {}),
                precedent=[{'decision': r['vote']} for r in local])


def decisions(predictions):
    return [p['decision'] for p in predictions]


def summarize(rows, outputs):
    stats = {}
    labels = [r[-1] for r in rows]
    for arm in methods:
        columns = {s: decisions(outputs[s][arm]) for s in source.FACTORS}
        stats[arm] = alignment.factor_summary(labels, columns)
        stats[arm]['by_style'] = {s: audit.learn.metrics(rows, group['parent'], group[arm])
                                  for s, group in outputs.items()}
    return stats


def run(root):
    inputs, rows, _, heads, packet = source.bound()
    manifest = read(root / 'features.json')
    if manifest['inputs'] != inputs or not manifest['synthetic'] or manifest['publishable']:
        raise ValueError('Unexpected feature source')
    anchor = rows['anchor']
    model = fit(anchor, {s: matrix(root, manifest, 'anchor', s, anchor) for s in source.STYLES})
    for field in heads:
        if not all(torch.equal(t, model['refit']['000'][field][k]) for k, t in heads[field].items()):
            raise ValueError('Refit did not reproduce the original head')
    path = root / 'anchor-model.pt'
    atomic_save(model, path)
    prior = read(source.PREVIOUS / 'predictions.json')
    combined = {s: {arm: [] for arm in methods} for s in source.STYLES}
    all_rows = []
    for g in source.prior.GROUPS:
        all_rows.extend(rows[g])
        for style in source.STYLES:
            features = matrix(root, manifest, g, style, rows[g])
            predictions = evaluate(rows[g], features, style, model, heads, packet)
            if style in ('000', '111'):
                previous = prior[g + ('-original' if style == '000' else '-rephrased')]
                if any(predictions[arm] != previous[arm] for arm in ('parent', 'local', 'precedent')):
                    raise ValueError('Historical predictions changed')
            for arm in methods:
                combined[style][arm].extend(predictions[arm])
    if combined['000']['local'] != combined['000']['center_local']:
        raise ValueError('Unchanged frame drifted')
    stats = summarize(all_rows, combined)
    for arm, result in stats.items():
        print(arm, 'correct', [x['correct'] for x in result['by_style'].values()], 'flips',
              [v['flips'] for v in result['factors'].values()], 'stable', result['stable'],
              'always correct', result['always_correct'], 'endpoints', result['endpoint_flips'])
    save(root / 'predictions.json', combined)
    save(root / 'result.json', dict(features=file_sha256(root / 'features.json'), script=file_sha256(__file__),
         module=file_sha256(alignment.__file__), model=file_sha256(path), predictions=file_sha256(root / 'predictions.json'),
         stats=stats, diagnostic_only=True, synthetic=True, publishable=False))


if __name__ == '__main__':
    torch.set_num_threads(2)
    run(Path(sys.argv[1]).resolve())
