"""Select source-evidence cases for review without assigning semantic truth labels."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'runs/research/crosswoz-visible-prefixes-v1'


def digest(path):
    h = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--per-group', type=int, default=8)
    args = parser.parse_args()
    output, runs = args.output.resolve(), (ROOT / 'runs').resolve()
    if output == runs or not output.is_relative_to(runs) or output.exists() or not output.parent.exists() or args.per_group < 1:
        parser.error('output must be a new file under runs, and per-group must be positive')
    manifest_path = SOURCE / 'summary.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    inputs, labels = SOURCE / 'train.inputs.jsonl', SOURCE / 'train.labels.jsonl'
    provenance = {p.name: digest(p) for p in (inputs, labels)}
    if any(provenance[p.name] != manifest['output_sha256'][p.name] for p in (inputs, labels)):
        raise ValueError('Export digest mismatch')
    pools = {'user_literal': [], 'system_only_literal': [], 'no_literal': []}
    with inputs.open(encoding='utf-8') as f, labels.open(encoding='utf-8') as g:
        for input_line, label_line in zip(f, g, strict=True):
            visible, label = json.loads(input_line), json.loads(label_line)
            user = [turn['content'] for turn in visible if turn['role'] == 'usr']
            system = [turn['content'] for turn in visible if turn['role'] == 'sys']
            for row in label['flag_true_raw_rows']:
                value = row[3]
                if not isinstance(value, str) or not value:
                    continue
                user_match = any(value in text for text in user)
                system_match = any(value in text for text in system)
                group = 'user_literal' if user_match else 'system_only_literal' if system_match else 'no_literal'
                key = json.dumps([label['dialogue_id'], label['message_index_zero_based'], row],
                                 ensure_ascii=False, separators=(',', ':'))
                h = sha256(('crosswoz-visible-review-v1:' + key).encode('utf-8')).hexdigest()
                pools[group].append((h, visible, label['dialogue_id'], label['message_index_zero_based'], row))
    # Distinct source dialogues across categories prevents repetitions within this queue.
    used, output_rows = set(), []
    for group in pools:
        for h, visible, dialogue_id, index, row in sorted(pools[group], key=lambda x: x[0]):
            if dialogue_id in used:
                continue
            used.add(dialogue_id)
            output_rows.append({'key': h, 'sampling_group': group, 'dialogue_id': dialogue_id,
                                'message_index_zero_based': index, 'visible_dialogue': visible,
                                'source_state_row': row, 'source_status': 'unverified_annotation',
                                'review': {'status': 'unknown', 'evidence_turns': [], 'reason': None}})
            if sum(item['sampling_group'] == group for item in output_rows) == args.per_group:
                break
        if sum(item['sampling_group'] == group for item in output_rows) != args.per_group:
            raise ValueError('Insufficient distinct dialogues for requested group')
    if any(digest(p) != provenance[p.name] for p in (inputs, labels)):
        raise RuntimeError('Export changed during selection')
    manifest_row = {'kind': 'manifest', 'source_sha256': provenance, 'source_manifest_sha256': digest(manifest_path),
                    'script_sha256': digest(Path(__file__)), 'per_group': args.per_group,
                    'selection': 'training split only; rank salted dialogue/turn/state tuple hash within literal-overlap group; no repeated dialogue in queue',
                    'limitations': ['Exact text match does not prove semantics, attribution, acceptance, or contradiction.',
                                    'Source labels and all review decisions remain unverified; queue is not a test set.',
                                    'Training portion and some dialogues were previously used by this project.',
                                    'Dialogue may contain names, commercial information, or other sensitive content; retain locally.']}
    with output.open('x', encoding='utf-8', newline='\n') as out:
        for item in [manifest_row, *output_rows]:
            out.write(json.dumps(item, ensure_ascii=False) + '\n')
    print(json.dumps({'output': str(output), 'cases': len(output_rows), 'groups': list(pools)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
