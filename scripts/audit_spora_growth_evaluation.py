"""Build a bound multi-dimension SPORA growth evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spora.growth_evaluation import write_growth_evaluation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--observation', type=Path, required=True)
    parser.add_argument('--growth-audit', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = write_growth_evaluation(
        args.output,
        args.protocol,
        args.observation,
        args.growth_audit,
    )
    print(json.dumps({
        'output': str(args.output.resolve()),
        'status': result['status'],
        'publish_ready': result['publish_ready'],
        'reasons': result['reasons'],
    }, ensure_ascii=False, sort_keys=True))


if __name__ == '__main__':
    main()
