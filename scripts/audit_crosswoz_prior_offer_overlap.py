"""Find known CrossWOZ offer-gate training dialogue IDs in new diagnostic splits."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from scripts.spora_crosswoz_offer_annotations import TRAIN_ACCEPT, TRAIN_NO_ACCEPT
from scripts.export_crosswoz_visible_prefixes import choose_split

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'runs/research/crosswoz-visible-prefixes-v1'
OUT = SOURCE / 'known-offer-training-overlap.json'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    summary_path = SOURCE / 'summary.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    seed = summary['parameters']['seed']
    references = TRAIN_ACCEPT + TRAIN_NO_ACCEPT
    known = {row[0] for row in references}
    by_split, rows_by_split = Counter(), Counter()
    for key in known:
        by_split[choose_split(key, seed)] += 1
    label_hashes = {}
    found = set()
    for split in ('train', 'calibration', 'dev'):
        path = SOURCE / f'{split}.labels.jsonl'
        label_hashes[split] = digest(path)
        if label_hashes[split] != summary['output_sha256'][path.name]:
            raise ValueError('Label file digest mismatch')
        with path.open(encoding='utf-8') as f:
            for line in f:
                row = json.loads(line)
                if row['dialogue_id'] in known:
                    found.add(row['dialogue_id'])
                    rows_by_split[split] += 1
        if digest(path) != label_hashes[split]:
            raise RuntimeError('Label file changed during scan')
    result = {'known_prior_references': len(references), 'known_prior_dialogues': len(known),
              'known_dialogues_found_in_export': len(found), 'known_dialogues_per_split': dict(by_split),
              'prefix_rows_from_known_dialogues_per_split': dict(rows_by_split),
              'input_sha256': label_hashes,
              'annotation_source_sha256': digest(ROOT / 'scripts/spora_crosswoz_offer_annotations.py'),
              'limitations': ['Only known TRAIN_ACCEPT and TRAIN_NO_ACCEPT references are checked.',
                              'Other prior CrossWOZ experiments and model pretraining may also overlap.',
                              'Dialogue overlap does not imply every individual turn appeared in prior training.',
                              'No model is evaluated and no source dialogue text is emitted.']}
    with OUT.open('x', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
