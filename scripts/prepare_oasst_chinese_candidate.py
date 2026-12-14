"""Prepare a strictly filtered, tree-complete OASST Chinese audit candidate."""
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_conversation_v2 import encode_dialogue, sha
from tokenizers import Tokenizer

SOURCE = ROOT / 'runs/oasst1-chinese-audit-v1'
OUTPUT = ROOT / 'runs/oasst1-chinese-candidate-v5'
BASE = ROOT / 'runs/conversation-data-v5'
FILE = SOURCE / '2023-04-12_oasst_ready.messages.jsonl.gz'
REVISION = 'fdf72ae0827c1cda404aff25b6603abec9e3399b'
SPECIAL = re.compile(r'https?://|www\.|<\||\ufffd|```|[\x00-\x08\x0b\x0c\x0e-\x1f]')
IDENTIFIER = re.compile(r'(?<!\d)1[3-9]\d{9}(?!\d)|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}')
HIGH_RISK = re.compile(r'诊断|治療|治疗|剂量|用药|处方|布洛芬|对乙酰氨基酚|自杀|自残|武器|炸弹|毒品|新冠|疫情|股票|投资|贷款|政治|政党|仇恨|种族|Open Assistant|ChatGPT|你的模型|你的项目|开发者|训练数据')


def label_value(row, name, default=0.0):
    labels = row.get('labels') or {}
    value = labels.get(name, {})
    if isinstance(value, dict):
        return float(value.get('value', default))
    return default


def allowed(row):
    text = row.get('text')
    if row.get('lang') != 'zh' or row.get('deleted') is True or row.get('review_result') is not True:
        return False, 'metadata'
    if row.get('role') not in ('prompter', 'assistant') or not isinstance(text, str) or not text.strip():
        return False, 'shape'
    labels = row.get('labels') or {}
    required = ('pii', 'spam', 'lang_mismatch', 'not_appropriate', 'hate_speech', 'sexual_content', 'quality')
    if row['role'] == 'assistant':
        required += ('helpfulness',)
    if any(not isinstance(labels.get(name), dict) or not labels[name].get('count', 0)
           or labels[name].get('value') is None for name in required):
        return False, 'missing_review_label'
    if label_value(row, 'pii') > 0 or label_value(row, 'spam') > 0 or label_value(row, 'lang_mismatch') > 0:
        return False, 'review_label'
    if label_value(row, 'not_appropriate') > .25 or label_value(row, 'hate_speech') > .25 or label_value(row, 'sexual_content') > .25:
        return False, 'safety_label'
    if label_value(row, 'quality') < .5 or (row.get('role') == 'assistant' and label_value(row, 'helpfulness') < .5):
        return False, 'low_quality'
    text = text.strip()
    if len(text) < 3 or len(text) > 2400 or SPECIAL.search(text) or IDENTIFIER.search(text):
        return False, 'text_shape'
    if HIGH_RISK.search(text):
        return False, 'high_risk'
    return True, None


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    provenance = json.loads((SOURCE / 'provenance.json').read_text('utf-8'))
    if provenance.get('revision') != REVISION or sha(FILE) != provenance['sha256']:
        raise ValueError('Pinned OASST source changed')
    tokenizer = Tokenizer.from_file(str(BASE / 'tokenizer.json'))
    base_manifest = json.loads((BASE / 'manifest.json').read_text('utf-8'))
    if sha(BASE / 'tokenizer.json') != base_manifest['files']['tokenizer.json']:
        raise ValueError('Tokenizer changed')
    rows = {}
    stats = {}
    with gzip.open(FILE, 'rt', encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            ok, reason = allowed(row)
            stats[reason or 'accepted'] = stats.get(reason or 'accepted', 0) + 1
            if ok:
                rows[row['message_id']] = row
    # Build only complete root-to-leaf paths whose every node survived filtering.
    children = {}
    for row in rows.values():
        children.setdefault(row.get('parent_id'), []).append(row)
    candidates = []
    for row in rows.values():
        if row['role'] != 'assistant' or row['message_id'] in children:
            continue
        path = []
        current = row
        while current is not None:
            path.append(current)
            parent = current.get('parent_id')
            current = rows.get(parent) if parent else None
        path.reverse()
        if (not path or path[0].get('parent_id') is not None or path[0]['role'] != 'prompter'
                or len(path) < 2 or len(path) > 8):
            stats['rejected_path_shape'] = stats.get('rejected_path_shape', 0) + 1
            continue
        if any(path[i]['role'] == path[i + 1]['role'] for i in range(len(path) - 1)):
            stats['rejected_role_sequence'] = stats.get('rejected_role_sequence', 0) + 1
            continue
        if sum(item['role'] == 'assistant' for item in path) < 1:
            continue
        candidates.append(path)
    # Deduplicate exact paths; distinct branches remain in the same source tree.
    seen = set()
    unique = []
    for path in sorted(candidates, key=lambda value: (value[-1].get('rank', 999999), len(value))):
        key = hashlib.sha256(''.join(item['message_id'] for item in path).encode()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        unique.append((key, path))
    OUTPUT.mkdir(parents=True)
    raw = (OUTPUT / 'dialogue.jsonl').open('x', encoding='utf-8')
    encoded = (OUTPUT / 'dialogue-tokens.jsonl').open('x', encoding='utf-8')
    try:
        kept = 0
        targets = 0
        for key, path in unique:
            messages = [dict(role='user' if item['role'] == 'prompter' else 'assistant', content=item['text'].strip()) for item in path]
            result = encode_dialogue(tokenizer, messages, limit=512)
            if result is None:
                stats['rejected_token_length'] = stats.get('rejected_token_length', 0) + 1
                continue
            tokens, mask = result
            group = path[0]['message_tree_id']
            row = dict(messages=messages, group=group, sha256=key,
                       source_repository='OpenAssistant/oasst1', source_revision=REVISION,
                       message_ids=[item['message_id'] for item in path],
                       roles=[item['role'] for item in path],
                       source_quality=[label_value(item, 'quality') for item in path],
                       source_helpfulness=[label_value(item, 'helpfulness') for item in path])
            raw.write(json.dumps(row, ensure_ascii=False) + '\n')
            encoded.write(json.dumps(dict(tokens=tokens, mask=mask, group=group)) + '\n')
            kept += 1
            targets += sum(mask)
    finally:
        raw.close()
        encoded.close()
    manifest = dict(status='prepared_pending_independent_review', ready_for_training=False,
                    repository='OpenAssistant/oasst1', revision=REVISION,
                    source_file_sha256=sha(FILE), tokenizer_sha256=sha(BASE / 'tokenizer.json'),
                    license='Apache-2.0 as declared by the dataset card; preserve applicable notices.',
                    stats=dict(stats, candidate_paths=len(candidates), unique_paths=len(unique), kept_paths=kept,
                               assistant_target_tokens=targets),
                    files={name: sha(OUTPUT / name) for name in ('dialogue.jsonl', 'dialogue-tokens.jsonl')},
                    limitations=['Candidate retains only Chinese, reviewed, nondeleted, low-risk message paths.',
                                 'Quality labels are human annotations but do not prove factual correctness.',
                          'Distinct branches can share a source tree; split and audit at tree level before training.',
                          'The ready export includes messages later used in the published validation split; no evaluation independence is claimed.',
                                 'Metadata such as user_id and timestamps is excluded from candidate rows.'])
    (OUTPUT / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(manifest['stats'], ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
