"""Compare two model review drafts; agreement is not human annotation or truth."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'runs/research/crosswoz-visible-prefixes-v1'
QUEUE = ROOT / 'review-queue-v1.jsonl'
FIRST = ROOT / 'model-review-draft-v1.json'
SECOND = ROOT / 'model-review-independent-v1.json'
OUT = ROOT / 'model-review-agreement-v1.json'
MAPPING = {
    '用户明确表达/接受': 'user_expressed', '用户明确表达或接受': 'user_expressed',
    '只有系统表达或推荐': 'system_only', '仅系统表达或推荐': 'system_only',
    '用户否定/拒绝': 'user_rejected', '用户否定或拒绝': 'user_rejected',
    '前缀不足/语义不确定': 'unknown', '前缀不足或语义不确定': 'unknown',
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    files = {path.name: digest(path) for path in (QUEUE, FIRST, SECOND)}
    with QUEUE.open(encoding='utf-8') as f:
        queue = [json.loads(line) for line in f]
    queue_by_key = {row['key']: row for row in queue[1:]}
    first, second = (json.loads(FIRST.read_text(encoding='utf-8')),
                     json.loads(SECOND.read_text(encoding='utf-8')))
    if first['source_queue_sha256'] != files[QUEUE.name] or second['输入队列摘要']['sha256'] != files[QUEUE.name]:
        raise ValueError('Review refers to a different queue')
    a = {row['candidate_key']: row for row in first['reviews']}
    b = {row['key']: row for row in second['样本']}
    if len(a) != len(first['reviews']) or len(b) != len(second['样本']) or set(a) != set(b) or set(a) != set(queue_by_key):
        raise ValueError('Candidate inventories differ or contain duplicates')
    matrix, mismatches = Counter(), []
    for key in sorted(a):
        x, y, source = a[key], b[key], queue_by_key[key]
        if x['dialogue_id'] != source['dialogue_id'] or y['dialogue_id'] != source['dialogue_id']:
            raise ValueError('Dialogue identity mismatch')
        if x['source_state_row'] != source['source_state_row'] or y['source_state_row'] != source['source_state_row']:
            raise ValueError('Candidate row mismatch')
        for evidence in x['supporting_turns'] + x['counter_or_qualifying_turns']:
            index = evidence['turn_index_zero_based']
            if not isinstance(index, int) or not 0 <= index < len(source['visible_dialogue']):
                raise ValueError('First review evidence index out of range')
            if evidence.get('role') != source['visible_dialogue'][index]['role']:
                raise ValueError('First review evidence role mismatch')
        if any(not isinstance(i, int) or not 0 <= i < len(source['visible_dialogue']) for i in y['证据轮次']):
            raise ValueError('Second review evidence index out of range')
        left, right = MAPPING[x['category']], MAPPING[y['判断']]
        matrix[(left, right)] += 1
        if left != right:
            mismatches.append({'key': key, 'first': left, 'second': right,
                               'sampling_group': source['sampling_group']})
    if any(digest(path) != files[path.name] for path in (QUEUE, FIRST, SECOND)):
        raise RuntimeError('Input changed during comparison')
    result = {'input_sha256': files, 'cases': len(a),
              'agreement_count': sum(count for (left, right), count in matrix.items() if left == right),
              'matrix': {f'{left}/{right}': count for (left, right), count in matrix.items()},
              'disagreements': mismatches,
              'limitations': ['Both reviewers are models, not independent humans; agreement is not ground truth.',
                              'Review categories classify evidence, not fact truth or authorization for persistent memory.',
                              'Twenty-four deliberately sampled examples are not representative.',
                              'The evidence index and role checks do not verify the logical sufficiency of the evidence.']}
    with OUT.open('x', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
