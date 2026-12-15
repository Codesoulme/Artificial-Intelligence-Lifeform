"""Compare protected examples and selective component updates on synthetic feedback."""

import argparse
import json
from pathlib import Path

import torch

from scripts import verify_spora_ui_pointer_feedback as audit


pilot = audit.pilot


def selective(parent, rows, x, before, active):
    result = {k: v.clone() for k, v in parent.items()}
    train = [i for i, row in enumerate(rows) if row['split'] == 'train']
    correct = [i for i, row in enumerate(rows) if row['split'] == 'feedback'
               and pilot.match(row, before[i])]
    if len(set(active)) != len(active) or any(
            type(i) is not int or not 0 <= i < len(rows) or rows[i]['split'] != 'feedback'
            or i in correct for i in active):
        raise ValueError('Invalid selective feedback')
    # Withdrawn mistakes must not survive as anchors for either component.
    feedback = sorted(correct + active)
    for field, parameter in [('layout', 'direction'), ('selected', 'slot_w')]:
        mistakes = [i for i in feedback if before[i][field] != rows[i][field]]
        if not mistakes:
            continue
        protected = train + [i for i in feedback if i not in mistakes]
        update = pilot.heads.feedback_head(parent, x[protected], x[mistakes],
                                           [rows[i] for i in mistakes])
        result[parameter] = update[parameter]
    return result


def run(folder, feedback, output):
    audit.verify(folder, feedback)
    rows, x = pilot.load(folder)
    parent = pilot.train(rows, x, [])
    before, baseline = pilot.score(rows, x, parent)
    corrections = [i for i, r in enumerate(rows) if r['split'] == 'feedback'
                   and not pilot.match(r, before[i])]
    protected = [i for i, r in enumerate(rows) if r['split'] in ('train', 'feedback')
                 and i not in corrections]
    variants = {
        'refit': pilot.train(rows, x, corrections),
        'orthogonal': audit.experiment.update(parent, rows, x, corrections),
        'protected': pilot.heads.feedback_head(parent, x[protected], x[corrections],
                                               [rows[i] for i in corrections]),
        'selective': selective(parent, rows, x, before, corrections),
    }
    results = dict(parent=dict(summary=baseline))
    for name, head in variants.items():
        predictions, summary = pilot.score(rows, x, head)
        fixed, lost = [], []
        for i, row in enumerate(rows):
            if pilot.match(row, before[i]) != pilot.match(row, predictions[i]):
                (fixed if pilot.match(row, predictions[i]) else lost).append(i)
        results[name] = dict(summary=summary, fixed=fixed, lost=lost)
    stages = json.loads((feedback / 'result.json').read_bytes())['stages']
    replay = {}
    for name in audit.STAGES:
        active = stages[name]['active']
        params = selective(parent, rows, x, before, active)
        predictions, summary = pilot.score(rows, x, params)
        if name == 'withdrawn' and (predictions != before or params.keys() != parent.keys()
                                    or any(not torch.equal(params[k], v) for k, v in parent.items())):
            raise ValueError('Selective rollback mismatch')
        replay[name] = dict(active=active, summary=summary, predictions_sha256=pilot.fingerprint(predictions))
    report = dict(format='spora-ui-pointer-retention-v1', synthetic=True, replay=replay,
                  feedback_sha256=audit.digest(feedback / 'result.json'),
                  code_sha256=audit.digest(Path(__file__)), results=results)
    with output.open('x', encoding='utf-8') as file:
        json.dump(report, file, indent=2, allow_nan=False)
    for name, result in results.items():
        print(name, {k: v['exact'] for k, v in result['summary'].items()}, result.get('lost'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('feedback', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    run(args.folder, args.feedback, args.output)
