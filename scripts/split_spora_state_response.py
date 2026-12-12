"""Split state-response data into location, role, and purchase expert sets."""

from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = {
    'train': ROOT / 'data/spora-state-response-train-v1-20261212.json',
    'dev': ROOT / 'data/spora-state-response-dev-v1-20261212.json',
    'heldout': ROOT / 'data/spora-state-response-heldout-v1-20261212.json',
}
MARKERS = {
    'location': '"locations"',
    'role': '"roles"',
    'purchase': '"purchase"',
}


def filtered_payload(domain, split):
    if domain not in MARKERS:
        raise ValueError('Unknown state-response domain')
    payload = json.loads(SOURCE[split].read_text(encoding='utf-8'))
    marker = MARKERS[domain]
    if split == 'heldout':
        scenarios = [
            scenario
            for scenario in payload['scenarios']
            if marker in scenario['turns'][0]['question']
        ]
        return {**payload, 'domain': domain, 'scenarios': scenarios}
    examples = [
        example
        for example in payload['examples']
        if marker in example['messages'][0]['content']
    ]
    return {**payload, 'domain': domain, 'examples': examples}


def write_json(path, payload):
    path.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + '\n',
        encoding='utf-8',
    )


def main():
    outputs = {}
    for domain in MARKERS:
        for split in SOURCE:
            payload = filtered_payload(domain, split)
            path = ROOT / f'data/spora-state-response-{domain}-{split}-v1-20261212.json'
            write_json(path, payload)
            key = f'{domain}_{split}'
            outputs[key] = {
                'path': str(path.relative_to(ROOT)).replace('\\', '/'),
                'sha256': sha256(path.read_bytes()).hexdigest(),
                'items': len(payload.get('examples', payload.get('scenarios', ()))),
            }
    print(json.dumps(outputs, ensure_ascii=False, sort_keys=True))


if __name__ == '__main__':
    main()
