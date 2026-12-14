"""Aggregate fact-level provenance coverage from value experience events."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _empty():
    return {
        'observations': 0,
        'exact': 0,
        'threshold_hits': 0,
        'coverage_sum': 0.0,
    }


def aggregate(events):
    if not isinstance(events, list):
        raise ValueError('Events must be a list')
    facts = defaultdict(_empty)
    routes = defaultdict(_empty)
    for event in events:
        if (
            not isinstance(event, dict)
            or event.get('kind') != 'value_experience'
        ):
            continue
        usage = event.get('provenance_usage')
        if not isinstance(usage, dict):
            continue
        route = event.get('provenance_route', 'unknown')
        for score in usage.get('per_evidence', []):
            if (
                not isinstance(score, dict)
                or not isinstance(score.get('fact_id'), str)
                or not score['fact_id']
            ):
                raise ValueError('Fact-level usage entry is invalid')
            coverage = score.get('coverage')
            exact = score.get('exact')
            if (
                isinstance(coverage, bool)
                or not isinstance(coverage, (int, float))
                or not 0 <= coverage <= 1
                or type(exact) is not bool
            ):
                raise ValueError('Fact-level usage score is invalid')
            for bucket in (facts[score['fact_id']], routes[route]):
                bucket['observations'] += 1
                bucket['exact'] += exact
                bucket['threshold_hits'] += coverage >= 0.2
                bucket['coverage_sum'] += float(coverage)

    def summarize(groups):
        result = {}
        for name in sorted(groups):
            row = groups[name]
            count = row['observations']
            result[name] = {
                'observations': count,
                'exact_rate': row['exact'] / count,
                'threshold_rate': row['threshold_hits'] / count,
                'mean_coverage': row['coverage_sum'] / count,
            }
        return result

    return {
        'facts': summarize(facts),
        'routes': summarize(routes),
    }


def load_events(path):
    path = Path(path)
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]


def run(args):
    events = load_events(args.journal)
    report = {
        'format': 'spora-provenance-rubric-audit-v1',
        'journal': str(args.journal),
        'summary': aggregate(events),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(report['summary'], ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--journal',
        type=Path,
        default=(
            ROOT
            / 'runs/research/deepseek-provenance-rubric-journal-v1.jsonl'
        ),
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=(
            ROOT
            / 'runs/research/deepseek-provenance-rubric-audit-v1.json'
        ),
    )
    run(parser.parse_args())
