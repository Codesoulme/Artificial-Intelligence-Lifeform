"""Audit expression choice separately from layout, button order and executable effects."""

import argparse
import json
from pathlib import Path

import torch

from scripts import capture_spora_ui_modalities as capture
from scripts import audit_spora_ui_pointer_feedback as feedback


pilot = capture.pilot
pooling = capture.pooling
ui = pilot.ui
MODES = capture.MODES
TARGETS = ((1, -1), (-1, 1), (1, 1))


def train(rows, vectors, method):
    if (not rows or any(r['split'] != 'train' for r in rows) or vectors.ndim != 2
            or len(rows) != len(vectors) or not torch.isfinite(vectors).all()
            or {r['mode'] for r in rows} != set(MODES)):
        raise ValueError('Invalid modality training data')
    indices = [MODES.index(r['mode']) for r in rows]
    if method == 'joint':
        labels = torch.eye(3)[indices]
    elif method == 'separate':
        labels = torch.tensor(TARGETS)[indices]
    else:
        raise ValueError('Unknown method')
    return pilot.heads._linear(vectors, labels)


def decode(scores):
    if scores.ndim != 1 or len(scores) not in (2, 3) or not torch.isfinite(scores).all():
        raise ValueError('Invalid mode scores')
    if len(scores) == 3:
        return MODES[int(scores.argmax())] if (scores == scores.max()).sum() == 1 else None
    signs = tuple(scores.sign().tolist())
    return MODES[TARGETS.index(signs)] if signs in TARGETS else None


def decide(mode, slots, vector, direction):
    if mode == 'text':
        return dict(mode=mode, layout='text', selected=[])
    if mode not in MODES:
        return dict(mode=None, layout=None, selected=None)
    selected = slots if None not in slots and len(set(slots)) == 2 else None
    return pooling.audit.apply_direction(dict(mode=mode, layout='row', selected=selected),
                                         vector[None], direction)


def score(rows, decisions):
    if len(rows) != len(decisions) or len(rows) % 3:
        raise ValueError('Incomplete triads')
    counts = {}
    for i in range(0, len(rows), 3):
        batch = rows[i:i+3]
        if (tuple(r['mode'] for r in batch) != MODES or len({r['split'] for r in batch}) != 1
                or batch[1]['layout'] != batch[2]['layout'] or batch[1]['selected'] != batch[2]['selected']):
            raise ValueError('Invalid modality triad')
        group = counts.setdefault(batch[0]['split'], dict(modes=[0]*3, structured=[0]*3, triads=0,
                                                           full_triads=0, unnecessary=0, abstain=0))
        correct = []
        exact = []
        for j, r in enumerate(batch):
            p = decisions[i+j]
            correct.append(p['mode'] == r['mode'])
            exact.append(correct[-1] and pilot.match(r, p))
            group['modes'][j] += correct[-1]
            group['structured'][j] += exact[-1]
            group['unnecessary'] += j == 0 and p['mode'] in ('mixed', 'controls')
            group['abstain'] += p['mode'] is None
        group['triads'] += all(correct)
        group['full_triads'] += all(exact)
    return counts


def check_actions(rows, decisions, effects):
    # Use predictions to construct the UI. Targets are used solely for scoring.
    clicks = 0
    for row, p in zip(rows, decisions, strict=True):
        if (p['mode'] not in ('mixed', 'controls') or p['mode'] != row['mode']
                or not pilot.match(row, p)):
            continue
        spec = feedback.page(p, effects)
        if (spec.root.type != row['layout'] or
                [node.props['label'] for node in spec.root.children] != row['selected']):
            raise ValueError('Incorrect button display')
        for node in spec.root.children:
            host = ui.host
            session = host.GenerativeUISession(host.LearnedRevisionState(host.RevisionState(), None, None, None))
            session.begin(row['question'], spec, ui_instance_id='check')
            host.render_terminal_ui(spec)
            session.render('terminal-markdown-v1')
            event = session.apply_action(node.id, node.actions[0].id, ui_instance_id='check', requires_outcome=True)
            payload = event['payload']['declared_payload']
            catalog = payload['catalog']
            output = ui.demo.execute(catalog, payload['intent'], feedback.VALUES)
            state = ui.demo.classify(catalog, feedback.VALUES, output)
            if (node.props['label'], catalog, state) != ui.CATALOG[node.id]:
                raise ValueError('Operation mismatch')
            session.record_outcome(event['event_id'], applied=True, state_code=state)
            session.revision_state.state.verify_event_ledger()
            clicks += 1
    return clicks


def load(folder, name, rows, base):
    data = torch.load(folder / (name + '.pt'), weights_only=True, map_location='cpu')
    features = data.pop('features')
    if data != pooling.capture.metadata(rows, base):
        raise ValueError('Incorrect feature source')
    if name == 'requests':
        if set(features) != {'mean', 'weighted', 'last'} or any(
                v.shape != (len(rows), 1536) or not torch.isfinite(v).all() for v in features.values()):
            raise ValueError('Invalid request features')
    elif features.shape != (len(rows), 5, 1536) or not torch.isfinite(features).all():
        raise ValueError('Invalid controls')
    return features


def run(source, layout, folder, out, verify):
    from scripts.deepseek_local_baseline import WEIGHT_SHA

    pooling.run(source, layout, layout / 'pooling', verify=True)
    history, old_x = pilot.load(source)
    parent = pilot.train(history, old_x, [])
    direction_path = layout / 'pooling' / 'heads.pt'
    direction = torch.load(direction_path, weights_only=True, map_location='cpu')['weighted']
    rows = capture.dataset()
    train_indices = [i for i, r in enumerate(rows) if r['split'] == 'train']
    held = [i for i, r in enumerate(rows) if r['split'] != 'train']
    test = [rows[i] for i in held]
    features = load(folder, 'requests', rows, WEIGHT_SHA)
    controls = load(folder, 'controls', test, WEIGHT_SHA)
    original, _ = pilot.score(test, controls, parent)
    effects = ui.demo.restart()
    results = {}
    params = {}
    for name, vectors in features.items():
        for method in ('joint', 'separate'):
            w, b = train([rows[i] for i in train_indices], vectors[train_indices], method)
            modes = [decode(s) for s in vectors[held].double() @ w + b]
            choices = [decide(mode, p['slots'], v, direction) for mode, p, v in
                       zip(modes, original, features['weighted'][held], strict=True)]
            key = name + '_' + method
            params[key] = dict(weight=w, bias=b)
            results[key] = dict(scores=score(test, choices), clicks=check_actions(test, choices, effects),
                                predictions=choices)
            print(key, results[key]['scores'], results[key]['clicks'])
    paths = [Path(p) for p in (__file__, capture.__file__, feedback.__file__, ui.__file__, ui.demo.__file__)]
    paths.extend([folder / 'controls.pt', folder / 'requests.pt', direction_path, layout / 'pooling' / 'result.json'])
    report = dict(format='spora-ui-modalities-v1', synthetic=True, results=results,
                  inputs={p.name: pooling.audit.digest(p) for p in paths})
    report_path = out / 'result.json'
    heads_path = out / 'heads.pt'
    if verify:
        stored = torch.load(heads_path, weights_only=True, map_location='cpu')
        if (json.loads(report_path.read_bytes()) != report or stored.keys() != params.keys()
                or any(stored[name].keys() != head.keys() or any(
                    stored[name][k].dtype != v.dtype or not torch.equal(stored[name][k], v)
                    for k, v in head.items()) for name, head in params.items())):
            raise ValueError('Modality replay mismatch')
    else:
        out.mkdir(parents=True, exist_ok=False)
        torch.save(params, heads_path)
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('source', 'layout', 'folder', 'out'):
        parser.add_argument(argument, type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    run(args.source, args.layout, args.folder, args.out, args.verify)
