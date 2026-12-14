"""Count source-state visibility and system query changes without exporting dialogue text."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import zipfile
import ijson

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / 'runs/research/crosswoz-train-20261127-v1'
SOURCE = SOURCE_DIR / 'train.json.zip'
OUTPUT = SOURCE_DIR / 'state-visibility-audit-v1.json'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def filled(value):
    return value not in (None, '', [], {})


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    initial_hash = digest(SOURCE)
    source_info = json.loads((SOURCE_DIR / 'source-inspection.json').read_text(encoding='utf-8'))
    if source_info['archive_sha256'] != initial_hash:
        raise ValueError('Training archive does not match source inspection')
    counts = Counter()
    with zipfile.ZipFile(SOURCE) as archive, archive.open('train.json') as stream:
        for _, dialogue in ijson.kvitems(stream, ''):
            counts['dialogues'] += 1
            hidden_seen = False
            for turn in dialogue['messages']:
                if turn['role'] == 'usr':
                    counts['user_turns'] += 1
                    hidden_turn = False
                    for row in turn['user_state']:
                        if not isinstance(row, list) or len(row) != 5 or type(row[4]) is not bool:
                            raise ValueError('Unexpected user state tuple')
                        mentioned, value = row[4], row[3]
                        counts['state_entries'] += 1
                        counts['mentioned_entries' if mentioned else 'unmentioned_entries'] += 1
                        if filled(value):
                            counts['filled_mentioned_entries' if mentioned else 'filled_unmentioned_entries'] += 1
                            hidden_turn |= not mentioned
                    counts['user_turns_with_filled_unmentioned'] += hidden_turn
                    hidden_seen |= hidden_turn
                elif turn['role'] == 'sys':
                    counts['system_turns'] += 1
                    before, after = turn['sys_state_init'], turn['sys_state']
                    if not isinstance(before, dict) or not isinstance(after, dict):
                        raise ValueError('Unexpected system state')
                    changes = []
                    for domain in set(before) | set(after):
                        left, right = before.get(domain, {}), after.get(domain, {})
                        if not isinstance(left, dict) or not isinstance(right, dict):
                            raise ValueError('Unexpected system state domain')
                        for slot in (set(left) | set(right)) - {'selectedResults'}:
                            if left.get(slot) != right.get(slot):
                                changes.append((left.get(slot), right.get(slot)))
                    counts['system_turns_with_query_change'] += bool(changes)
                    counts['changed_query_slots'] += len(changes)
                    for old, new in changes:
                        if filled(old) and not filled(new):
                            counts['filled_to_empty'] += 1
                        elif not filled(old) and filled(new):
                            counts['empty_to_filled'] += 1
                        else:
                            counts['other_changes'] += 1
                else:
                    raise ValueError('Unexpected dialogue role')
            counts['dialogues_with_filled_unmentioned'] += hidden_seen
    if digest(SOURCE) != initial_hash:
        raise RuntimeError('Archive changed during analysis')
    result = {'source_sha256': initial_hash, 'counts': dict(counts),
              'interpretation': ['Mention flag follows official README: whether mentioned in previous turns; exact timing relative to current message requires task-specific verification.',
                                 'Filled but unmentioned entries can expose planned values to an online model before user utterance; they must not be passed as observed facts.',
                                 'System initial/final differences represent database query changes, not necessarily user-approved changes.',
                                 'Counts are source-label properties, not independent proof of accuracy or persistent-personal-memory relevance.',
                                 'SelectedResults excluded from system query differences; no test set read.']}
    with OUTPUT.open('x', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
