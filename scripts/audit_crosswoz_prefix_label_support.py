"""Count literal label-value support in separated visible dialogue prefixes.

Literal overlap is a retrieval diagnostic, not fact verification. It does not
infer whether the user accepted or negated a value.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    runs = (ROOT / 'runs').resolve()
    if output == runs or not output.is_relative_to(runs) or output.exists() or not output.parent.exists():
        parser.error('output must be a new file under runs with an existing parent')
    manifest = json.loads((source / 'summary.json').read_text(encoding='utf-8'))
    counts = {}
    hashes = {}
    for partition in ('train', 'calibration', 'dev'):
        inputs, labels = (source / f'{partition}.inputs.jsonl', source / f'{partition}.labels.jsonl')
        for path in (inputs, labels):
            hashes[path.name] = digest(path)
            if hashes[path.name] != manifest['output_sha256'][path.name]:
                raise ValueError('Input does not match export manifest')
        c = Counter()
        with inputs.open(encoding='utf-8') as a, labels.open(encoding='utf-8') as b:
            for first, second in zip(a, b, strict=True):
                visible, label = json.loads(first), json.loads(second)
                c['prefixes'] += 1
                if any(set(turn) != {'role', 'content'} or turn['role'] not in ('usr', 'sys') for turn in visible):
                    raise ValueError('Unexpected model input fields')
                user = [turn['content'] for turn in visible if turn['role'] == 'usr']
                system = [turn['content'] for turn in visible if turn['role'] == 'sys']
                for row in label['flag_true_raw_rows']:
                    value = row[3]
                    c['flag_true_rows'] += 1
                    if not isinstance(value, str) or not value:
                        c['non_string_or_empty'] += 1
                        continue
                    c['nonempty_string_rows'] += 1
                    in_user = any(value in text for text in user)
                    in_system = any(value in text for text in system)
                    c['literal_in_user'] += in_user
                    c['literal_system_only'] += in_system and not in_user
                    c['no_literal_match'] += not (in_user or in_system)
        counts[partition] = dict(c)
        if any(digest(p) != hashes[p.name] for p in (inputs, labels)):
            raise RuntimeError('Export changed during analysis')
    report = {'source_manifest_sha256': digest(source / 'summary.json'),
              'input_sha256': hashes, 'counts': counts,
              'interpretation': ['Exact substring only; paraphrases, normalization, lists and other types are not semantically aligned.',
                                 'A value in a user utterance can still be negated, hypothetical, quoted or attributed to someone else.',
                                 'A system-only literal cannot establish a user preference or authorization.',
                                 'Flag-true state rows are source labels, not validated facts. Corpus and split were previously used in the project.',
                                 'No model was run and no individual memory was modified.']}
    with output.open('x', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
