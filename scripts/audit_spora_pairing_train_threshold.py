"""Select diagnostic thresholds on training scores; apply once to stored development scores."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from spora.research_oracle_event_pairing import metrics

ROOT = Path(__file__).resolve().parents[1]


def canonical(event):
    return tuple(sorted(tuple(a) for a in event))


def convert(row):
    return {'events': [canonical(x['arguments']) for x in row['event_sources']]}


def predictions(row, threshold, cap):
    choices = [(float(c['model_score']), canonical(c['arguments'])) for c in row['candidates']]
    choices = sorted((x for x in choices if x[0] >= threshold), key=lambda x: (-x[0], x[1]))
    return [event for _, event in choices[:cap]]


def evaluate(rows, threshold, cap):
    groups = [convert(row) for row in rows]
    predicted = [predictions(row, threshold, cap) for row in rows]
    return metrics(groups, predicted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result_path, target = args.result.resolve(), args.output.resolve()
    runs = (ROOT / 'runs').resolve()
    if target == runs or not target.is_relative_to(runs) or target.exists() or not target.parent.exists():
        parser.error('output must be a new file inside runs with an existing parent')
    raw = result_path.read_bytes()
    result = json.loads(raw)
    cap = result['settings']['max_events']
    train = result['groups']['train']
    dev = result['groups']['development']
    thresholds = [i / 100 for i in range(5, 100, 5)]
    subsets = {'all': train, 'multiple_events': [x for x in train if x['distinct_events'] > 1]}
    curves = {name: [{'threshold': t, 'metrics': evaluate(rows, t, cap)} for t in thresholds]
              for name, rows in subsets.items()}
    chosen = {name: max(curve, key=lambda x: (x['metrics']['event_f1'] or 0, x['threshold']))['threshold']
              for name, curve in curves.items() if subsets[name]}
    choices = {'original_0.5': 0.5, **{f'train_{k}_event_f1': v for k, v in chosen.items()}}
    dev_multi = [row for row in dev if row['distinct_events'] > 1]
    evaluation = {name: {'threshold': t, 'all': evaluate(dev, t, cap),
                         'multiple_events': evaluate(dev_multi, t, cap)} for name, t in choices.items()}
    if sha256(result_path.read_bytes()).digest() != sha256(raw).digest():
        raise RuntimeError('Result changed while auditing')
    out = {'experiment_result_sha256': sha256(raw).hexdigest(), 'training_curves': curves,
           'threshold_choices': choices, 'development': evaluation,
           'limitations': ['Scores were obtained from the head used to fit the same training data; calibration is in-sample.',
                           'Development was intentionally selected using labels and is diagnostic, not independent final evaluation.',
                           'Labels are potentially incomplete; unannotated events may be counted as errors.',
                           'Gold spans, trigger and event type are supplied; no memory writing or automatic extraction evaluated.']}
    with target.open('x', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps({'output': str(target), 'choices': choices, 'development': evaluation}, ensure_ascii=False))


if __name__ == '__main__':
    main()
