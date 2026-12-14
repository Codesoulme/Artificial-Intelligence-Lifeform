"""Count exact shared dialogue prefixes across local diagnostic splits."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'runs/research/crosswoz-visible-prefixes-v1'
OUTPUT = SOURCE / 'exact-prefix-overlap.json'


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    manifest = json.loads((SOURCE / 'summary.json').read_text(encoding='utf-8'))
    sets, hashes, totals = {}, {}, {}
    for split in ('train', 'calibration', 'dev'):
        path = SOURCE / f'{split}.inputs.jsonl'
        hashes[split] = digest(path)
        if hashes[split] != manifest['output_sha256'][path.name]:
            raise ValueError('Input digest mismatch')
        counter = Counter()
        with path.open(encoding='utf-8') as f:
            for line in f:
                prefix = json.loads(line)
                normalized = json.dumps(prefix, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()
                counter[sha256(normalized).hexdigest()] += 1
        sets[split] = counter
        totals[split] = {'rows': sum(counter.values()), 'unique': len(counter)}
        if digest(path) != hashes[split]:
            raise RuntimeError('Input changed during scan')
    pairs = {}
    for left, right in (('train', 'calibration'), ('train', 'dev'), ('calibration', 'dev')):
        both = sets[left].keys() & sets[right].keys()
        pairs[f'{left}/{right}'] = {'shared_unique': len(both),
                                    'left_rows': sum(sets[left][key] for key in both),
                                    'right_rows': sum(sets[right][key] for key in both)}
    result = {'input_sha256': hashes, 'splits': totals, 'pairs': pairs,
              'limitations': ['Exact full prefixes only, including role and original text; no fuzzy or semantic duplicate search.',
                              'A shared short prefix need not mean the full conversations or labels are identical.',
                              'This does not inspect overlap with earlier project training or base pretraining.']}
    with OUTPUT.open('x', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
