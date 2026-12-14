"""Append one explicit outcome for a recorded value experience."""

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spora.value_experience import VALUE_OUTCOMES, ValueExperienceStore


def run(args):
    store = ValueExperienceStore(args.journal)
    event = store.record_outcome(
        args.experience_id,
        args.outcome,
        text=args.text,
        source=args.source,
        score=args.score,
    )
    print(json.dumps(event, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--journal', type=Path, required=True)
    parser.add_argument('--experience-id', required=True)
    parser.add_argument('--outcome', choices=tuple(VALUE_OUTCOMES), required=True)
    parser.add_argument('--text')
    parser.add_argument('--source')
    parser.add_argument('--score', type=float)
    run(parser.parse_args())
