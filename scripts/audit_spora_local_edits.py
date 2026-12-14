"""Fit sparse readout corrections from the live subset of the previous synthetic ledger."""

import argparse
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_scoped_alias as scope
from scripts.run_spora_revision_pairs import read, save, file_sha256
from spora import research_local_edits as edits
from spora.language_training import atomic_save
import torch


learn = scope.learning
PREVIOUS = ROOT / 'runs/research/spora-scoped-alias-v1-20261214'
PIN = '9faae3dbba46c5995ce3ea3dd6e771cfad0d35a93107dca2f58986a64b842d88'
ARMS = ('parent', 'shared', 'precedent', 'local', 'reversed')


def load(path):
    return torch.load(path, weights_only=True, map_location='cpu')


def sources():
    initial, recall, final = [read(PREVIOUS / name) for name in ('initial.json', 'recalled.json', 'verified.json')]
    if (file_sha256(PREVIOUS / 'verified.json') != PIN or initial['inputs'] != scope.bindings()
            or recall['parent'] != file_sha256(PREVIOUS / 'initial.json')
            or final['parent'] != file_sha256(PREVIOUS / 'recalled.json')
            or recall['filtered'] != file_sha256(PREVIOUS / 'filtered.pt') or not final['filtered_exact']):
        raise ValueError('Invalid parent or filtered parameter file')
    log = scope.verify_ledger_segments(initial['segments'] + [recall['segment'], final['post_checks']], PREVIOUS)
    trace = scope.ScopedAliasTrace.replay(log['events'])
    old, dev = scope.partitions()
    observations = {}
    for group in learn.ROUNDS:
        for i, (row, feature) in enumerate(zip(old[group], learn.tensor(group, old[group]), strict=True)):
            observations[f'{group}:{i}:review'] = (*row[:3], feature)
    pairs = edits.reviewed_pairs(trace, observations)
    kept = {p.receipt.removesuffix(':review') for p in pairs}
    if (kept != set(final['retained_support']) or kept != scope.active_support(trace, old)
            or any(dict(scope.support(old))[p.receipt.removesuffix(':review')][-1] != p.label for p in pairs)):
        raise ValueError('Unexpected source reviews')
    heads = load(learn.HEAD)
    shared = load(PREVIOUS / 'filtered.pt')
    scope.check_equal(shared, scope.fit(old, heads, kept))
    inputs = dict(parent=PIN, ledger=log['head_hash'], code=file_sha256(__file__),
                  module=file_sha256(edits.__file__), prototype=file_sha256(learn.HEAD),
                  shared=recall['filtered'], support=sorted(kept))
    return inputs, old, dev, heads, pairs, shared


def compare(rows, matrix, heads, shared, packet, opposite, *, paired):
    parent = scope.predict(rows, matrix, heads, {})
    outputs = {'parent': parent, 'shared': scope.predict(rows, matrix, heads, shared),
               'precedent': [], 'local': [], 'reversed': []}
    for (field, a, b, _), feature, base in zip(rows, matrix, parent, strict=True):
        args = heads, field, a, b, feature
        result = edits.local_read(packet, *args)
        if not result['sources'] and (result['margin'] != base['margin'] or result['decision'] != base['decision']):
            raise ValueError('Changed unrelated query')
        outputs['local'].append(result)
        outputs['precedent'].append({'decision': result['vote']})
        outputs['reversed'].append(edits.local_read(opposite, *args))
    stats = {}
    for arm, answers in outputs.items():
        stats[arm] = learn.metrics(rows, parent, answers) | {
            'deferred': sum(x['decision'] == 'uncertain' for x in answers)}
        if paired:
            if len(rows) % 2 or any(rows[i][:2] != rows[i+1][:2] or {rows[i][-1], rows[i+1][-1]} != {'alias', 'change'}
                                    for i in range(0, len(rows), 2)):
                raise ValueError('Invalid paired comparison')
            stats[arm]['both'] = sum(all(answers[j]['decision'] == rows[j][-1] for j in (i, i+1))
                                     for i in range(0, len(rows), 2))
    stats['local']['routed'] = sum(bool(x['sources']) for x in outputs['local'])
    stats['local']['vote_disagreements'] = sum(x['decision'] != x['vote'] for x in outputs['local'])
    return stats, outputs


def old_data(old, dev):
    rows = {g: old[g] for g in ('regression', 'transfer')} | dev
    features = {}
    for g in rows:
        if g in dev:
            path = PREVIOUS / (g + '.pt')
            if file_sha256(path) != read(PREVIOUS / 'initial.json')['features'][g]:
                raise ValueError('Changed historical features')
            features[g] = load(path)
        else:
            features[g] = learn.tensor(g, rows[g])
    return rows, features


def sensitivity(old, rows, features, outputs, pairs, heads):
    stats = {}
    for omit in pairs:
        other = [p for p in pairs if p.receipt != omit.receipt]
        active = {p.receipt.removesuffix(':review') for p in other}
        shared, local = scope.fit(old, heads, active), edits.fit_local(heads, other)
        key = edits.edit_key(omit.field, omit.before, omit.after)
        counts = Counter()
        flips = []
        for group, cases in rows.items():
            raw = scope.predict(cases, features[group], heads, shared)
            for i, ((f, a, b, label), x) in enumerate(zip(cases, features[group], strict=True)):
                same = key is not None and edits.edit_key(f, a, b) == key
                region = 'matched' if same else 'outside'
                counts[region] += 1
                for arm, value in [('shared', raw[i]), ('local', edits.local_read(local, heads, f, a, b, x))]:
                    base = outputs[group][arm][i]
                    if base['margin'] != value['margin']:
                        counts[f'{arm}_{region}_scores'] += 1
                    if value['decision'] != base['decision']:
                        counts[f'{arm}_{region}_flips'] += 1
                        flips.append([arm, group, i, label, base['decision'], value['decision']])
                    if arm == 'local' and not same and base != value:
                        raise ValueError('Nonlocal deletion effect')
        stats[omit.receipt] = dict(counts=counts, flips=flips)
    return stats


def check_packet(saved, rebuilt):
    if saved.keys() != rebuilt.keys():
        raise ValueError('Different edit classes')
    for key, entry in saved.items():
        expected = rebuilt[key]
        if (entry['sources'] != expected['sources'] or entry['vote'] != expected['vote']
                or not all(torch.equal(entry[k], expected[k]) for k in ('keys', 'values'))):
            raise ValueError('Changed learned state')


def run(root):
    inputs, old, dev, heads, pairs, shared = sources()
    root.mkdir(exist_ok=False)
    packet = edits.fit_local(heads, pairs)
    reverse = edits.fit_local(heads, pairs, reverse=True)
    path = root / 'local.pt'
    atomic_save({'packet': packet, 'sources': inputs, 'publishable': False, 'synthetic': True}, path)
    check_packet(load(path)['packet'], packet)
    rows, features = old_data(old, dev)
    stats, outputs = {}, {}
    for group in rows:
        stats[group], outputs[group] = compare(rows[group], features[group], heads, shared, packet, reverse,
                                                paired=group in dev)
        print(group, {k: (v['correct'], v['lost']) for k, v in stats[group].items()}, flush=True)
    effects = sensitivity(old, rows, features, outputs, pairs, heads)
    total = sum((Counter(r['counts']) for r in effects.values()), Counter())
    print('Sensitivity', total)
    save(root / 'predictions.json', outputs)
    save(root / 'deletion.json', effects)
    save(root / 'manifest.json', dict(inputs=inputs, stats=stats, sensitivity=total, groups=len(packet),
         artifacts={p.name: file_sha256(p) for p in (path, root / 'predictions.json', root / 'deletion.json')},
         bytes=path.stat().st_size, synthetic=True, publishable=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    torch.set_num_threads(2)
    run(parser.parse_args().output.resolve())
