"""Attach structured provenance evidence to the provenance SFT curriculum."""

from hashlib import sha256
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spora.provenance import render_provenance_facts, select_provenance_facts


TRAIN_IN = ROOT / 'data/spora-provenance-curriculum-train-v2-20261213.json'
DEV_IN = ROOT / 'data/spora-provenance-curriculum-dev-v2-20261213.json'
TRAIN_OUT = ROOT / 'data/spora-provenance-evidence-sft-train-v1-20261213.json'
DEV_OUT = ROOT / 'data/spora-provenance-evidence-sft-dev-v1-20261213.json'
MANIFEST = ROOT / 'data/spora-provenance-evidence-sft-manifest-v1-20261213.json'


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def build(path, split):
    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    examples = []
    skipped = 0
    for example in payload['examples']:
        user_message, answer_message = example['messages']
        question = user_message['content']
        facts = select_provenance_facts(question)
        if not facts:
            skipped += 1
            continue
        examples.append({
            'category': example['category'],
            'evidence_fact_ids': [fact['id'] for fact in facts],
            'messages': [
                {
                    'role': 'user',
                    'content': (
                        render_provenance_facts(facts)
                        + '\n\n用户问题：'
                        + question
                    ),
                },
                answer_message,
            ],
        })
    return {
        'format': 'spora-provenance-evidence-sft-v1',
        'split': split,
        'scope': (
            'Provenance evidence plus question to answer. '
            'No assistant role, persona or fixed refusal.'
        ),
        'examples': examples,
    }, skipped


def run():
    train, train_skipped = build(TRAIN_IN, 'train')
    dev, dev_skipped = build(DEV_IN, 'dev')
    for path, payload in ((TRAIN_OUT, train), (DEV_OUT, dev)):
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + '\n',
            encoding='utf-8',
        )
    MANIFEST.write_text(
        json.dumps({
            'format': 'spora-provenance-evidence-sft-manifest-v1',
            'train_examples': len(train['examples']),
            'dev_examples': len(dev['examples']),
            'train_skipped_without_evidence': train_skipped,
            'dev_skipped_without_evidence': dev_skipped,
            'train_sha256': digest(TRAIN_OUT),
            'dev_sha256': digest(DEV_OUT),
        }, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'train': len(train['examples']),
        'dev': len(dev['examples']),
        'train_skipped': train_skipped,
        'dev_skipped': dev_skipped,
    }))


if __name__ == '__main__':
    run()
