"""Combine existing open-chat heldout files without changing their turns."""

import argparse
import hashlib
import json
from pathlib import Path


def combine(paths):
    scenarios = []
    sources = []
    for path in paths:
        payload = json.loads(path.read_text(encoding='utf-8'))
        rows = payload.get('scenarios', [])
        if not rows:
            raise ValueError(f'Heldout source has no scenarios: {path}')
        prefix = path.stem
        for row in rows:
            scenarios.append({
                **row,
                'name': f'{prefix}/{row["name"]}',
            })
        sources.append({
            'path': str(path),
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'scenarios': len(rows),
            'turns': sum(len(row.get('turns', ())) for row in rows),
        })
    names = [row['name'] for row in scenarios]
    if len(names) != len(set(names)):
        raise ValueError('Combined heldout scenarios have duplicate names')
    return {
        'format': 'spora-open-chat-combined-heldout-v1',
        'scope': 'Existing heldout turns preserved verbatim; no training or rule tuning.',
        'sources': sources,
        'scenarios': scenarios,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('sources', nargs='+', type=Path)
    options = parser.parse_args()
    if options.output.exists():
        raise FileExistsError('Preserve the previous combined heldout')
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(
        json.dumps(combine(options.sources), ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
