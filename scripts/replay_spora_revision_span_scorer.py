"""Replay a saved revision span scorer from cached hidden states."""

import argparse
import json
from pathlib import Path

from scripts.audit_spora_layer24_opening_window import digest, store_json, torch
from scripts.train_spora_revision_extractor import resolve_spans
from scripts.train_spora_revision_span_scorer import evaluate, scored_rows
from spora.research_revision_span_scorer import RevisionSpanScorer


def main(args):
    cache = torch.load(args.cache, map_location='cpu', weights_only=True)
    by_name = {row['name']: row for row in cache['rows']}
    rows = resolve_spans(json.loads(args.test.read_text(encoding='utf-8')))
    data = []
    for row in rows:
        source = by_name.get(row['name'])
        if source is None or source['text'] != row['text']:
            raise ValueError(f'Cache mismatch for {row["name"]}')
        data.append({'name': row['name'], 'text': row['text'], 'spans': row['spans'],
                     'hidden': source['hidden']})
    training = json.loads(args.result.read_text(encoding='utf-8'))
    width = 5 * data[0]['hidden'].shape[-1] + 6
    head = RevisionSpanScorer(width)
    head.load_state_dict(torch.load(args.head, map_location='cpu', weights_only=True))
    head.eval()
    thresholds = tuple(training['threshold'])
    report = evaluate(scored_rows(head, data), rows, thresholds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    store_json(args.output, {
        'thresholds': thresholds,
        'test': report,
        'sources': {str(path): digest(path) for path in (args.cache, args.test, args.head, args.result)},
    })
    print({key: report[key] for key in
           ('rows', 'exact_rows', 'correct_spans', 'extra_spans', 'span_precision', 'span_recall')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('test', type=Path)
    parser.add_argument('head', type=Path)
    parser.add_argument('result', type=Path)
    parser.add_argument('output', type=Path)
    main(parser.parse_args())
