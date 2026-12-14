"""Inspect actual write-parser name spans without writing to any individual."""
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]
import torch
from torch.nn import functional as F
from scripts import deepseek_spora_runtime_chat as runtime
from scripts.deepseek_spora_natural_observation_transaction_pilot import build_components
from scripts.deepseek_spora_natural_observation_transaction_pilot import route
from scripts.deepseek_spora_interleaved_natural_transaction import SOURCE, HEADS

OUT = ROOT / 'runs/deepseek-spora-natural-write-span-diagnostic-20261116.json'
CASES = (
    ('known', '小林', '小林偏爱的饮料是咖啡。'),
    ('near', '小林子', '小林子偏爱的饮料是咖啡。'),
    ('near', '小林林', '小林林偏爱的饮料是咖啡。'),
    ('near', '小林娜', '小林娜偏爱的饮料是咖啡。'),
    ('near', '林小林', '林小林偏爱的饮料是咖啡。'),
    ('known', '小梅', '小梅偏爱的饮料是茶。'),
    ('known', '阿远', '阿远偏爱的饮料是果汁。'),
    ('known', '阿宁', '阿宁偏爱的饮料是豆浆。'),
)


def selected_text(text, selected, offsets, start):
    if selected.ndim != 1 or offsets.ndim != 2 or offsets.shape != (len(selected), 2):
        raise ValueError('Invalid token span input')
    chars = set()
    for index in selected.nonzero(as_tuple=True)[0].tolist():
        left, right = (int(value) - int(start) for value in offsets[index].tolist())
        if not 0 <= left < right <= len(text):
            return None
        chars.update(range(left, right))
    if not chars or max(chars) - min(chars) + 1 != len(chars):
        return None
    return ''.join(text[i] for i in sorted(chars))


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {'base': runtime.MODEL / 'model.safetensors', 'integrated': SOURCE, 'heads': HEADS,
             'write_locator': route.LOCATOR / 'locator.pt', 'write_binding': route.BINDING / 'binding.pt',
             'legacy_polarity': route.POLARITY / 'gate.pt', 'legacy_value': route.VALUE}
    hashes = {key: runtime.sha(path) for key, path in paths.items()}
    if hashes['base'] != runtime.WEIGHT_SHA:
        raise ValueError('Base provenance mismatch')
    runtime.CHECKPOINT = SOURCE
    with tempfile.TemporaryDirectory(prefix='spora-write-span-') as directory:
        runtime.WORKING_CHECKPOINT = Path(directory) / 'not-created.pt'
        chat = runtime.load_chat(natural_write_heads_path=HEADS)
        tokenizer, locator, binding, _polarity, _pd, _value, _vd, bases = build_components(chat)
        rows = []
        for group, expected, text in CASES:
            vectors, masks, offsets, starts = route.feature_batch(
                chat.base, tokenizer, [{'text': text, 'start': 0, 'end': 0, 'positive': True}])
            token_vectors = torch.cat([F.layer_norm(vectors[:, i].float(), (vectors.shape[-1],))
                                       for i in range(2)], dim=-1)
            with torch.inference_mode():
                scores = locator(token_vectors).squeeze(-1).sigmoid()[0]
                selected, single = route.single_span_mask(scores, masks[0])
                span = route.pooled(vectors, selected.unsqueeze(0)).detach()
                indices, similarities = route.predict(span.cpu(), binding['weights'], bases)
            actual = selected_text(text, selected, offsets[0], starts[0]) if single else None
            accepted = bool(single and indices[0, 0] == indices[0, 1]
                            and (similarities[0] >= binding['threshold']).all())
            rows.append({'group': group, 'text': text, 'expected_span': expected,
                         'selected_span': actual, 'single': bool(single),
                         'indices': indices[0].tolist(), 'similarities': similarities[0].tolist(),
                         'address_accepted': accepted, 'span_exact': actual == expected})
            print(json.dumps({'case': len(rows), 'group': group, 'selected': actual,
                              'accepted': accepted}, ensure_ascii=False), flush=True)
        if runtime.WORKING_CHECKPOINT.exists():
            raise ValueError('Read-only diagnostic created a checkpoint')
    if any(runtime.sha(path) != hashes[key] for key, path in paths.items()):
        raise ValueError('Protected source changed')
    summary = {}
    for group in ('known', 'near'):
        subset = [row for row in rows if row['group'] == group]
        summary[group] = {'cases': len(subset), 'span_exact': sum(row['span_exact'] for row in subset),
                          'address_accepted': sum(row['address_accepted'] for row in subset),
                          'truncated': sum(row['selected_span'] is not None
                                           and row['selected_span'] != row['expected_span']
                                           and row['selected_span'] in row['expected_span'] for row in subset)}
    result = {'summary': summary, 'rows': rows, 'source_sha256': hashes,
              'seconds': time.perf_counter() - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Eight previously used, manually authored name forms and fixed sentences.',
                              'Only subject span and address projection measured; no write or guard invoked.',
                              'A complete text span or correct index does not authenticate an individual.',
                              'No independently sampled population, homonyms, alias or open-domain writing.']}
    with OUT.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
