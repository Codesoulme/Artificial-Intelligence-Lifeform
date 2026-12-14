"""Test whether prefix span scores respond to later fact attribution."""
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch
from scripts import deepseek_spora_runtime_chat as runtime
from scripts.deepseek_spora_general_subject_locator import extract, pack
from scripts.deepseek_spora_interleaved_natural_transaction import HEADS, SOURCE, source_paths
from scripts.deepseek_spora_joint_span_probe import SpanSelector
from scripts.deepseek_spora_subject_span_type_probe import token_span

PARENT = ROOT / 'runs/deepseek-spora-relation-subject-replay-20261116'
OUT = ROOT / 'runs/deepseek-spora-causal-subject-diagnostic-20261117.json'
PAIRS = (
    ('阿宁和小梅是同事，前者喜欢茶，后者喜欢咖啡。',
     '阿宁和小梅是同事，前者喜欢咖啡，后者喜欢茶。', ('阿宁', '小梅')),
    ('小林与小梅是朋友，前者喜欢豆浆，后者喜欢果汁。',
     '小林与小梅是朋友，前者喜欢果汁，后者喜欢豆浆。', ('小林', '小梅')),
    ('阿宁和小林一起出行，前者住在北京，后者住在上海。',
     '阿宁和小林一起出行，前者住在上海，后者住在北京。', ('阿宁', '小林')),
)


def span_score(head, item, name):
    row = item['row']
    start = row['text'].find(name)
    if start < 0 or row['text'].count(name) != 1:
        raise ValueError('Expected one occurrence of candidate')
    gold, exact = token_span(item['offsets'], item['start'], start, start + len(name), item['subject_mask'])
    indices = gold.nonzero(as_tuple=True)[0]
    if not exact or not len(indices) or indices[-1] - indices[0] + 1 != len(indices):
        raise ValueError('Name is not exactly representable')
    x, mask, _, _ = pack([item])
    width = x.shape[1]
    with torch.inference_mode():
        logits = head(x, mask)[0]
    return {'span_score': float(logits[1 + int(indices[0]) * width + int(indices[-1])]),
            'features': item['features'][indices].clone(), 'choice': int(logits.argmax()),
            'abstain_score': float(logits[0])}


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    start = time.perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {**source_paths(), 'head': PARENT / 'head.pt', 'head_report': PARENT / 'result.json'}
    hashes = {name: runtime.sha(path) for name, path in paths.items()}
    data = torch.load(paths['head'], map_location='cpu', weights_only=True)
    report = json.loads(paths['head_report'].read_text(encoding='utf-8'))
    if (hashes['base'] != runtime.WEIGHT_SHA or hashes['head'] != report['head_sha256']
            or any(data['source_sha256'][key] != hashes[key] for key in source_paths())):
        raise ValueError('Source provenance mismatch')
    rows = [{'text': text, 'label': None} for pair in PAIRS for text in pair[:2]]
    runtime.CHECKPOINT = SOURCE
    with tempfile.TemporaryDirectory(prefix='spora-causal-subject-') as directory:
        runtime.WORKING_CHECKPOINT = Path(directory) / 'not-created.pt'
        chat = runtime.load_chat(natural_write_heads_path=HEADS)
        items = extract(chat, rows)
        if runtime.WORKING_CHECKPOINT.exists():
            raise ValueError('Unexpected individual file')
    head = SpanSelector(items[0]['features'].shape[-1]).eval()
    head.load_state_dict(data['state'], strict=True)
    results = []
    for i, (first, second, names) in enumerate(PAIRS):
        per_name = []
        for name in names:
            left = span_score(head, items[2 * i], name)
            right = span_score(head, items[2 * i + 1], name)
            if left['features'].shape != right['features'].shape:
                raise ValueError('Prefix tokenization changed')
            per_name.append({'name': name, 'feature_max_difference': float((left['features'] - right['features']).abs().max()),
                             'span_score_difference': abs(left['span_score'] - right['span_score'])})
        results.append({'pair': i, 'candidates': per_name})
    if any(runtime.sha(path) != hashes[name] for name, path in paths.items()):
        raise ValueError('Protected source changed')
    result = {'pairs': results, 'source_sha256': hashes, 'seconds': time.perf_counter() - start,
              'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Same-prefix authored sentences with multiple facts and no requested target.',
                              'Span logits alone do not evaluate abstention, other spans, identity, or actual writes.',
                              'Causal invariance is architectural; numerical differences depend on kernel precision.',
                              'No training, independent natural-data evaluation, or production model change.']}
    with OUT.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(results, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
