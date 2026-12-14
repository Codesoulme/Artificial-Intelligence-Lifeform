"""Export event candidates for human adjudication; no automatic truth labels.

The result is a new, local JSONL under runs. Source annotations and decisions are
separate: source presence is not confirmation, and unannotated is not false.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'runs/research/fewfc-20261127/rearranged/train_base.json'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def canonical(items):
    return tuple(sorted(tuple(item) for item in items))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--partition', choices=('train', 'development'), default='development')
    args = parser.parse_args()
    target = args.output.resolve()
    runs = (ROOT / 'runs').resolve()
    result_path = args.result.resolve()
    if not target.is_relative_to(runs) or target == runs or target.exists():
        parser.error('output must be a new file inside runs')
    if not target.parent.exists():
        parser.error('output parent must already exist')
    source_hash, result_hash = digest(SOURCE), digest(result_path)
    result = json.loads(result_path.read_text(encoding='utf-8'))
    source_recorded = result['source_sha256'].get(str(SOURCE.resolve()))
    if source_recorded != source_hash:
        raise ValueError('Source digest differs from the experiment')
    rows = [json.loads(line) for line in SOURCE.read_text(encoding='utf-8').splitlines()]
    exports = []
    for group in result['groups'][args.partition]:
        if group['distinct_events'] <= 1:
            continue
        texts = []
        for ref in group['records']:
            row = rows[ref['line'] - 1]
            if row['id'] != ref['source_id']:
                raise ValueError('Source id differs from stored reference')
            texts.append(row['content'])
        if not texts or len(set(texts)) != 1:
            raise ValueError('Text sources do not agree')
        text = texts[0]
        if sha256(text.encode('utf-8')).hexdigest() != group['text_sha256']:
            raise ValueError('Text digest differs from experiment')
        annotated = {canonical(event['arguments']) for event in group['event_sources']}
        chosen = {mode: {canonical(event) for event in events}
                  for mode, events in group['predictions'].items()}
        for candidate in group['candidates']:
            args_tuple = canonical(candidate['arguments'])
            for _, start, end in args_tuple:
                if not 0 <= start < end <= len(text):
                    raise ValueError('Invalid candidate offset')
            identity = json.dumps([group['text_sha256'], group['type'], group['trigger'], args_tuple],
                                  ensure_ascii=False, separators=(',', ':'))
            exports.append({
                'candidate_key': sha256(identity.encode('utf-8')).hexdigest(),
                'partition': args.partition, 'text_sha256': group['text_sha256'],
                'source_records': group['records'], 'text': text, 'type': group['type'],
                'trigger': {'span': group['trigger'], 'word': text[slice(*group['trigger'])]},
                'arguments': [{'role': role, 'span': [start, end], 'word': text[start:end]}
                              for role, start, end in args_tuple],
                'source_annotation': 'observed' if args_tuple in annotated else 'unannotated',
                'source_references': [event['references'] for event in group['event_sources']
                                      if canonical(event['arguments']) == args_tuple],
                'score': candidate['model_score'],
                'predicted_by': [mode for mode, events in chosen.items() if args_tuple in events],
                'adjudication': 'unknown', 'reviewer': None, 'rationale': None,
            })
    keys = [row['candidate_key'] for row in exports]
    if len(keys) != len(set(keys)):
        raise ValueError('Candidate identity collision')
    if digest(SOURCE) != source_hash or digest(result_path) != result_hash:
        raise RuntimeError('Inputs changed during export')
    header = {'kind': 'manifest', 'schema': 1, 'source_sha256': source_hash,
              'experiment_result_sha256': result_hash, 'partition': args.partition,
              'selection': 'all enumerated candidates from scored multi-event groups',
              'label_policy': 'adjudication defaults to unknown even for source-annotated candidates; confirmed_present and confirmed_absent require documented independent review',
              'limitations': ['Only scored, representable source groups; no unseen candidate spans or missing events',
                              'Development selection may use labels; this file is not an independent final test',
                              'Review must preserve unknown when context or source evidence is insufficient']}
    with target.open('x', encoding='utf-8', newline='\n') as out:
        for item in [header, *exports]:
            out.write(json.dumps(item, ensure_ascii=False) + '\n')
    print(json.dumps({'output': str(target), 'candidate_rows': len(exports),
                      'groups': len({(r['text_sha256'], r['type'], tuple(r['trigger']['span'])) for r in exports}),
                      'source_observed': sum(r['source_annotation'] == 'observed' for r in exports)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
