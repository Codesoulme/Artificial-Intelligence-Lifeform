"""Two synthetic feedback rounds, frozen transfer set, replay controls and artifact rollback."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import extract_spora_feedback_features as source
from scripts.run_spora_revision_pairs import file_sha256, read, save
from spora.language_training import atomic_save
from spora.research_admission_learning import adapted_margin, residual_bank
from spora.research_revision_ledger import verify_ledger_segments, write_ledger_segment
from spora.research_revision_state import RevisionState
from spora.research_ttt_ntp import LowRankFastWeight
import torch


FEATURES = ROOT / 'runs/research/spora-feedback-features-v1-20261214'
HEAD = source.parent.replay.SOURCE / 'prototype.pt'
FIELDS = ('residence', 'occupation')
ARMS = ('direct', 'protected', 'reversed')
ROUNDS = ('feedback1', 'feedback2')
KIND = 'synthetic.admission_feedback.v1'


def bind():
    manifest = read(FEATURES / 'manifest.json')
    if (manifest['inputs'] != source.inputs() or file_sha256(source.__file__) !=
            '662887c0de72c4f9f2ed9204ba42e1bb99bf33d8d8d73d8c7f7fd5dd7a7c5970'
            or manifest['parent_reproduced'] != 72 or manifest['synthetic'] is not True):
        raise ValueError('Unbound frozen features')
    paths = [Path(__file__), HEAD, FEATURES / 'manifest.json', *(ROOT / 'spora' / f'{name}.py' for name in
             ('research_admission_learning', 'research_ttt_ntp', 'research_relation_chain', 'research_revision_ledger'))]
    return {str(p): file_sha256(p) for p in paths}


def tensor(group, rows):
    path = FEATURES / f'{group}.pt'
    if file_sha256(path) != read(FEATURES / 'manifest.json')['features'][group]:
        raise ValueError('Feature digest mismatch')
    matrix = torch.load(path, map_location='cpu', weights_only=True)
    if (matrix.ndim != 2 or len(matrix) != len(rows) or not torch.isfinite(matrix).all()
            or not torch.allclose(matrix.norm(dim=1), torch.ones(len(rows)), atol=1e-5)):
        raise ValueError('Invalid frozen features')
    return matrix


def receipt(group, index, row):
    field, a, b, target = row
    return {'round': group, 'index': index, 'field': field, 'before': a, 'after': b,
            'target': target, 'source_sha256': source.PINS[source.FEEDBACK]}


def validated_examples(events, partitions, features, count):
    expected = [(group, i, row) for group in ROUNDS[:count] for i, row in enumerate(partitions[group])]
    grouped = {f: [] for f in FIELDS}
    for event, (group, index, row) in zip(events, expected, strict=True):
        key = f'{group}:{index}'
        if (event['kind'] != KIND or event['source'] != 'system' or event['confidence'] != 0
                or event['event_id'] != key or event['idempotency_key'] != key
                or event['payload'] != receipt(group, index, row)):
            raise ValueError('Unexpected feedback provenance or label')
        grouped[row[0]].append((features[group][index], row[-1]))
    return grouped


def fit(heads, anchors, examples, arm):
    if arm not in ARMS:
        raise ValueError('Unknown feedback arm')
    banks = {}
    for field in FIELDS:
        rows = examples[field]
        if arm == 'reversed':
            rows = [(x, {'alias': 'change', 'change': 'alias'}[label]) for x, label in rows]
        bank = residual_bank(heads[field], rows, anchors=None if arm == 'direct' else anchors[field])
        banks[field] = {'keys': bank.keys, 'values': bank.values}
    return banks


def train(root):
    hashes, partitions = bind(), source.partitions()
    root.mkdir(exist_ok=False)
    heads = torch.load(HEAD, map_location='cpu', weights_only=True)
    anchors = tensor('anchor', partitions['anchor'])
    grouped = {field: torch.stack([x for x, row in zip(anchors, partitions['anchor'], strict=True) if row[0] == field])
               for field in FIELDS}
    state = RevisionState()
    segments, artifacts, features = [], {}, {}
    for number, group in enumerate(ROUNDS, 1):
        features[group] = tensor(group, partitions[group])
        start = state.ledger_event_count
        for i, row in enumerate(partitions[group]):
            key = f'{group}:{i}'
            state.append_ledger_event(KIND, receipt(group, i, row), source='system', confidence=0.,
                                      idempotency_key=key, event_id=key)
        batch = state.ledger_events[start:]
        segments.append(write_ledger_segment(root, batch, start_version=start,
            initial_parent_hash=batch[0]['parent_hash'], initial_parent_event_id=batch[0]['parent_event_id']))
        ledger = verify_ledger_segments(segments, root)
        examples = validated_examples(ledger['events'], partitions, features, number)
        for arm in ARMS:
            key = f'{group}-{arm}'
            path = root / f'{key}.pt'
            base = artifacts[f'{ROUNDS[0]}-{arm}'] if number == 2 else hashes[str(HEAD)]
            atomic_save({'banks': fit(heads, grouped, examples, arm), 'ledger': ledger['head_hash'],
                         'rollback': base, 'arm': arm, 'synthetic': True}, path)
            artifacts[key] = file_sha256(path)
    if bind() != hashes:
        raise ValueError('Inputs changed')
    save(root / 'manifest.json', {'inputs': hashes, 'segments': segments, 'artifacts': artifacts,
         'synthetic': True, 'publishable': False, 'ridge': .1, 'gates': read(source.FEEDBACK)['gates']})
    print('Saved two versions of three arms; no regression or transfer feature tensors used for fitting')


def predict(rows, matrix, heads, banks):
    out = []
    for (field, before, after, _), x in zip(rows, matrix, strict=True):
        numeric = source.coordinate_signal(field, before, after)
        score = adapted_margin(heads[field], x, banks.get(field))
        out.append({'decision': numeric or source.label(score), 'margin': score})
    return out


def metrics(rows, base, trial):
    changes = [(row[-1], a['decision'], b['decision']) for row, a, b in zip(rows, base, trial, strict=True)]
    return {'n': len(rows), 'correct': sum(y == b for y, a, b in changes),
            'gained': sum(a != y == b for y, a, b in changes), 'lost': sum(a == y != b for y, a, b in changes),
            'false_changes': sum(y != 'change' and b == 'change' for y, a, b in changes),
            'missed_changes': sum(y == 'change' and b != 'change' for y, a, b in changes)}


def verify(root):
    manifest = read(root / 'manifest.json')
    if manifest['inputs'] != bind() or manifest['gates'] != read(source.FEEDBACK)['gates']:
        raise ValueError('Incompatible learning bundle')
    partitions = source.partitions()
    heads = torch.load(HEAD, map_location='cpu', weights_only=True)
    features = {k: tensor(k, rows) for k, rows in partitions.items()}
    anchors = {f: torch.stack([x for x, row in zip(features['anchor'], partitions['anchor'], strict=True)
                               if row[0] == f]) for f in FIELDS}
    artifacts = manifest['artifacts']
    sizes = {}

    def load(arm, number):
        if number == 0:
            return {}
        key = f'{ROUNDS[number-1]}-{arm}'
        path = root / f'{key}.pt'
        if file_sha256(path) != artifacts[key]:
            raise ValueError('Changed residual')
        sizes[key] = path.stat().st_size
        packet = torch.load(path, map_location='cpu', weights_only=True)
        ledger = verify_ledger_segments(manifest['segments'][:number], root)
        parent = artifacts[f'feedback1-{arm}'] if number == 2 else file_sha256(HEAD)
        if (packet['ledger'] != ledger['head_hash'] or packet['rollback'] != parent
                or packet['arm'] != arm or packet['synthetic'] is not True):
            raise ValueError('Broken feedback version chain')
        examples = validated_examples(ledger['events'], partitions, features, number)
        rebuilt = fit(heads, anchors, examples, arm)
        if not all(torch.equal(rebuilt[f][k], packet['banks'][f][k]) for f in FIELDS for k in ('keys', 'values')):
            raise ValueError('Feedback replay changed the learned state')
        return {f: LowRankFastWeight(**packet['banks'][f]) for f in FIELDS}

    def evaluate(banks):
        return {g: predict(partitions[g], features[g], heads, banks) for g in partitions}

    predictions = {'parent': evaluate({})}
    expected = [json.loads(line)['combined'] for line in (source.PREVIOUS / 'answers.jsonl').read_text('utf8').splitlines()]
    if [v['decision'] for v in predictions['parent']['regression']] != expected:
        raise ValueError('Original predictions not reproduced')
    for arm in ARMS:
        for number, group in enumerate(ROUNDS, 1):
            predictions[f'{group}-{arm}'] = evaluate(load(arm, number))
        for number, key in ((1, f'feedback1-{arm}'), (0, 'parent')):
            if evaluate(load(arm, number)) != predictions[key]:
                raise ValueError('Rollback changed predictions')
    summary = {}
    for key, groups in predictions.items():
        summary[key] = {g: metrics(partitions[g], predictions['parent'][g], answers) for g, answers in groups.items()}
    gates = manifest['gates']
    chosen = summary['feedback2-protected']
    new = chosen['transfer']
    passed = (new['gained'] - new['lost'] >= gates['minimum_net_gain'] and new['lost'] <= gates['max_new_regressions']
              and chosen['regression']['lost'] <= gates['max_old_regressions'] and new['false_changes'] <= gates['max_false_changes']
              and new['correct'] > summary['feedback2-reversed']['transfer']['correct'])
    if bind() != manifest['inputs']:
        raise ValueError('Drift while verifying')
    save(root / 'predictions.json', predictions)
    save(root / 'result.json', {'summary': summary, 'screen_pass': passed, 'synthetic': True, 'publishable': False,
         'manifest': file_sha256(root / 'manifest.json'), 'predictions': file_sha256(root / 'predictions.json'),
         'bytes': sizes, 'rollback_exact': True, 'rebuild_exact': True})
    for key, groups in summary.items():
        print(key, groups['transfer'], 'old losses', groups['regression']['lost'])
    print('Screen:', passed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('stage', choices=('train', 'verify'))
    args = parser.parse_args()
    torch.set_num_threads(2)
    (train if args.stage == 'train' else verify)(args.output.resolve())
