"""Build a small, provenance-bound OASST1 subset for limited research SFT.

The upstream candidate was not approved as a corpus. This script only exports
the explicitly reviewed rows selected below and keeps the original evidence
bound to the output.
"""

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'runs/oasst1-chinese-candidate-v5/dialogue.jsonl'
SOURCE_MANIFEST = ROOT / 'runs/oasst1-chinese-candidate-v5/manifest.json'
REVIEW = ROOT / 'reports/P38-oasst1-chinese-v5-review.json'
OUTPUT = ROOT / 'data/oasst1-reviewed-open-chat-v1-20261212.json'

SELECTED_LINES = {
    2: 'Constraint-following meal suggestions; no high-risk claim observed.',
    4: 'Stable general study habits; answer fits the requested five items.',
    32: 'Bounded idiom-chain task with a valid continuation.',
    43: 'Multi-turn Traditional-to-Simplified conversion with explicit context.',
    55: 'Stable cooking-practice advice with concrete steps.',
    61: 'Subjective reflection on starlight; no factual assertion used as truth.',
    70: 'Stable explanation of why GPUs suit repeated matrix operations.',
    74: 'Limited statement of Chinese-language ability without memory claims.',
    91: 'Stable Earth-equator approximation and basic geometry.',
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def validate_pairing(messages):
    if len(messages) < 2 or len(messages) % 2:
        raise ValueError('A selected path must contain complete user/assistant pairs')
    for index, message in enumerate(messages):
        expected = 'user' if index % 2 == 0 else 'assistant'
        if message.get('role') != expected or not isinstance(message.get('content'), str):
            raise ValueError('A selected path has an invalid role or text field')
        if not message['content'].strip():
            raise ValueError('A selected path contains empty text')


def build_payload(source_path=SOURCE, manifest_path=SOURCE_MANIFEST, review_path=REVIEW,
                  selected_lines=SELECTED_LINES):
    rows = read_jsonl(source_path)
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    review = json.loads(review_path.read_text(encoding='utf-8'))
    review_rows = {row['line']: row for row in review['row_reviews']}

    expected_source = review['manifest']['files']['dialogue.jsonl']['sha256']
    source_hash = digest(source_path)
    if source_hash != expected_source or manifest['files']['dialogue.jsonl'] != expected_source:
        raise ValueError('OASST1 source digest changed or no longer matches the review')
    if review.get('approved_for_pilot') is not False or review.get('training_performed') is not False:
        raise ValueError('The upstream review status changed; inspect it before regenerating')

    training = []
    selection = []
    groups = set()
    for line, rationale in sorted(selected_lines.items()):
        if not 1 <= line <= len(rows):
            raise ValueError(f'Selected line {line} is outside the source')
        row = rows[line - 1]
        reviewed = review_rows.get(line)
        if reviewed is None or reviewed.get('decision') != 'pass':
            raise ValueError(f'Line {line} is not an explicit pass in the source review')
        if reviewed['path_sha256'] != row.get('sha256'):
            raise ValueError(f'Line {line} no longer matches the reviewed path digest')
        if row['group'] in groups:
            raise ValueError('Selection must contain at most one path per source tree')
        validate_pairing(row['messages'])
        groups.add(row['group'])

        pairs = []
        for index in range(0, len(row['messages']), 2):
            user = row['messages'][index]['content']
            assistant = row['messages'][index + 1]['content']
            if user in {question for conversation in training for question, _ in conversation}:
                raise ValueError('Selected user turns must be unique')
            pairs.append([user, assistant])
        training.append(pairs)
        selection.append({
            'line': line,
            'group': row['group'],
            'path_sha256': row['sha256'],
            'message_ids': row['message_ids'],
            'quality': row.get('source_quality'),
            'helpfulness': row.get('source_helpfulness'),
            'review_reason': reviewed['reason'],
            'selection_rationale': rationale,
        })

    return {
        'format': 'spora-reviewed-dialogue-subset-v1',
        'status': 'limited_subset_approved_for_research_sft',
        'scope': 'Small, non-independent research SFT subset; not a general chat benchmark.',
        'source_repository': manifest['repository'],
        'source_revision': manifest['revision'],
        'declared_license': manifest['license'],
        'source_candidate_sha256': source_hash,
        'source_manifest_sha256': digest(manifest_path),
        'review_report_sha256': digest(review_path),
        'review_status': {
            'upstream_approved_for_pilot': review['approved_for_pilot'],
            'upstream_training_performed': review['training_performed'],
            'reviewer': review['review_scope'].get('method'),
            'limitations': review['review_scope']['limitations'],
        },
        'selection_policy': [
            'Only rows explicitly marked pass by P38 are eligible.',
            'One path per source tree; complete user/assistant pairs are retained.',
            'Medical, safety, identity-memory, current-fact and disputed-content rows are excluded.',
            'Pass means no blocking issue was observed, not a guarantee of factual correctness.',
        ],
        'limitations': [
            'Nine source trees and ten assistant targets are too small to certify general chat ability.',
            'The ready export includes messages later used in public validation; no independence is claimed.',
            'The license is the dataset card declaration, not a completed legal or per-message rights audit.',
            'This subset must be evaluated against a newly frozen independent suite.',
        ],
        'selected_rows': selection,
        'training': training,
    }


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    payload = build_payload()
    assistant_targets = sum(len(conversation) for conversation in payload['training'])
    payload['counts'] = {
        'source_rows': len(read_jsonl(SOURCE)),
        'selected_paths': len(payload['training']),
        'source_trees': len({row['group'] for row in payload['selected_rows']}),
        'assistant_targets': assistant_targets,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(payload['counts'], ensure_ascii=False))


if __name__ == '__main__':
    main()
