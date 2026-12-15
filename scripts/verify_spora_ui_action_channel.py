"""Reacquire action likelihoods, then replay the historical ledger against SQLite."""

import argparse
import json
from pathlib import Path

import torch

from scripts import audit_spora_ui_action_channel as channel


choice = channel.choice
recall = channel.recall
demo = recall.spoken.demo
audit = recall.audit
UNSEEN = (
    ('按从小到大的次序列出', '按从大到小的次序列出', '筛出所有正值', '筛出所有负值'),
    ('大的放后头', '小的放后头', '删掉小于或等于零的数', '删掉大于或等于零的数'),
    ('开头最小末尾最大', '开头最大末尾最小', '零以下和零都别留', '零以上和零都别留'),
    ('别把大数排第一，要小数在前', '别把小数排第一，要大数在前', '不留负值也不留零', '不留正值也不留零'),
)
VALUES = [2, -11, 0, 42, -6, 2]


def execute(labels, effects):
    if None in labels or len(set(labels)) != len(labels):
        return None
    results = []
    for label in labels:
        _, catalog, goal = tuple(recall.pilot.ui.CATALOG.values())[choice.LABELS.index(label)]
        intent = effects[catalog]['effects'].suggest(catalog, goal)
        if not intent:
            raise ValueError('Missing verified operation')
        output = demo.execute(catalog, intent, VALUES)
        if demo.classify(catalog, VALUES, output) != goal:
            raise ValueError('Wrong observed effect')
        results.append(output)
    return results


def expected():
    return {label: values for label, values in zip(
        ('升序', '降序', '只看正数', '只看负数'),
        (sorted(VALUES), sorted(VALUES, reverse=True), [x for x in VALUES if x > 0],
         [x for x in VALUES if x < 0]), strict=True)}


def replay(evidence, results, effects, baseline):
    samples = recall.observations(evidence['journal'])
    pairs = recall.capture.pairs()
    target = expected()
    stages = {}
    for name in ('initial', *audit.STAGES):
        active = [] if name == 'initial' else evidence['stages'][name]['active']
        index = recall.memory.ActionMemory(choice.LABELS, samples, active)
        if active and choice.options(index)['combined'] != results['references']:
            raise ValueError('Scores do not match remaining evidence')
        predictions, outputs = [], []
        counts = {}
        for row, original in zip(pairs, baseline, strict=True):
            labels = ([results['guesses'][s] for s in recall.capture.split(row['question'])]
                      if active else original)
            predictions.append(labels)
            actual = execute(labels, effects)
            outputs.append(actual)
            group = counts.setdefault(row['split'], dict(executed=0, correct=0))
            group['executed'] += actual is not None
            group['correct'] += actual == [target[label] for label in row['selected']]
        stages[name] = dict(counts=counts, predictions=predictions, outputs=outputs,
                            support={e.phrase: list(e.sources) for e in index.examples})
    if stages['initial'] != stages['withdrawn']:
        raise ValueError('Rollback changed operation or effect')
    return stages


def run(source, spoken_dir, folder, replay_only):
    channel.run(source, spoken_dir, folder, verify=True)
    evidence = json.loads((spoken_dir / 'feedback' / 'evidence.json').read_bytes())
    samples = recall.observations(evidence['journal'])
    index = recall.memory.ActionMemory(choice.LABELS, samples, evidence['stages']['learned']['active'])
    options = choice.options(index)
    old = choice.cases() + [p for group in channel.outcomes.EXTRA + channel.FRESH for p in group]
    old += sorted(set(recall.capture.phrases()) - set(old))
    fresh = [p for group in UNSEEN for p in group]
    if len(set(fresh)) != 16 or set(old).intersection(fresh):
        raise ValueError('Repeated validation phrase')
    items = old + fresh
    texts = [(f'操作：{candidate}\n用户的说法：', item)
             for style in ('names', 'combined') for item in items for candidate in options[style]]
    output = folder / 'execution.json'
    if replay_only:
        saved = json.loads(output.read_bytes())
        raw = saved['raw']
    else:
        if output.exists():
            raise FileExistsError(output)
        raw = channel.collect(texts)
    data = torch.tensor(raw, dtype=torch.double).reshape(2, len(items), 4)
    prior = json.loads((folder / 'channel.json').read_bytes())
    scores = torch.tensor(prior['scores'], dtype=torch.double).reshape(3, len(old), 4)
    effects = demo.restart()
    validation = {}
    decisions = {}
    for j, style in enumerate(('names', 'combined')):
        diff = (scores[2*j] - data[j, :len(old)]).abs()
        results = channel.evaluate(items, data[j])
        decisions[style] = results['guesses']
        if any(results['guesses'][p] != prior['results'][style]['guesses'][p] for p in old):
            raise ValueError('Reacquired decisions differ')
        observed = [execute([results['guesses'][p]], effects) for p in fresh]
        target = expected()
        good = [actual == [target[choice.LABELS[i % 4]]] for i, actual in enumerate(observed)]
        validation[style] = dict(max_difference=float(diff.max()), outputs=observed, exact=sum(good),
                                 pairs=sum(good[i] and good[i+1] for i in range(0, 16, 2)))
        print(style, float(diff.max()), validation[style]['exact'], validation[style]['pairs'])
    baseline = json.loads((folder / 'result.json').read_bytes())['results']['initial']['methods']['exact']['actions']
    stages = replay(evidence, dict(guesses=decisions['combined'], references=options['combined']),
                    effects, baseline)
    print(stages['learned']['counts'])
    report = dict(format='spora-ui-channel-execution-v1', synthetic=True, validation=validation,
                  raw=raw, stages=stages, script=audit.digest(Path(__file__)),
                  inputs=choice.pilot.fingerprint(texts), source=audit.digest(folder / 'channel.json'))
    if replay_only:
        if saved != report:
            raise ValueError('Execution replay mismatch')
    else:
        with output.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('source', 'spoken_dir', 'folder'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--replay-only', action='store_true')
    args = parser.parse_args()
    run(args.source, args.spoken_dir, args.folder, args.replay_only)
