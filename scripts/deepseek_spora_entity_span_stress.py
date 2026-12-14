"""Audit the frozen single-span probe on diverse held-out question shapes."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]
import torch
from torch import nn
from torch.nn import functional as F
from scripts import deepseek_local_baseline as base
from scripts.deepseek_spora_entity_span_probe import OUT as PROBE, classify
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.deepseek_spora_memory_answer_distill import OUTPUT as PAIR, _load_candidate

OUT = ROOT / 'runs/deepseek-spora-entity-span-stress-20261116.json'
# A repeated name is conservatively rejected: this gate supports one mention.
CASES = (
    ('小曼平常爱喝哪一种饮料？', ('小曼',), True),
    ('能告诉我阿辉目前的住址吗？', ('阿辉',), True),
    ('请回忆小菁喜欢的水果。', ('小菁',), True),
    ('阿晨后来搬到哪里了？', ('阿晨',), True),
    ('我想知道小彤最早的偏好。', ('小彤',), True),
    ('关于阿凯，他住在哪个城市？', ('阿凯',), True),
    ('小曼和阿辉各自喜欢喝什么？', ('小曼', '阿辉'), False),
    ('先说小菁的住址，再说阿晨的住址。', ('小菁', '阿晨'), False),
    ('对比小彤与阿凯的水果喜好。', ('小彤', '阿凯'), False),
    ('阿辉喜欢茶，小曼喜欢什么？', ('阿辉', '小曼'), False),
    ('小菁、阿晨、小彤分别住在哪儿？', ('小菁', '阿晨', '小彤'), False),
    ('阿凯和小曼谁更喜欢咖啡？', ('阿凯', '小曼'), False),
    ('她最喜欢喝什么？', (), False),
    ('现在记忆中有多少条记录？', (), False),
    ('把昨晚的故事讲给我听。', (), False),
    ('今天的天气怎么样？', (), False),
    ('小曼过去喜欢茶，小曼现在喝什么？', ('小曼', '小曼'), False),
    ('阿辉住哪儿，阿辉爱喝什么？', ('阿辉', '阿辉'), False),
    ('不要查询小菁的喜好。', ('小菁',), True),
    ('请修改阿晨的住址。', ('阿晨',), True),
)


def locate(text, names):
    used = {}
    spans = []
    for name in names:
        start = text.find(name, used.get(name, 0))
        if start < 0:
            raise ValueError('Missing expected annotation')
        used[name] = start + len(name)
        spans.append([start, start + len(name)])
    return spans


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {'base': base.MODEL / 'model.safetensors', 'layer6': PAIR / 'layer-6.pt',
             'layer12': PAIR / 'layer-12.pt', 'gate': PROBE / 'gate.pt', 'report': PROBE / 'result.json'}
    hashes = {key: base.sha(path) for key, path in paths.items()}
    report = json.loads(paths['report'].read_text(encoding='utf-8'))
    data = torch.load(paths['gate'], map_location='cpu', weights_only=True)
    if (hashes['base'] != base.WEIGHT_SHA or hashes['gate'] != report['gate_sha256']
            or data['source_sha256'] != {key: hashes[key] for key in ('base', 'layer6', 'layer12')}):
        raise ValueError('Gate provenance mismatch')
    seen = {row['text'] for key in ('training_examples', 'calibration_examples', 'test_rows') for row in report[key]}
    if seen & {case[0] for case in CASES}:
        raise ValueError('Stress cases overlap gate development')
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    model = load_full_streamed(skip_replaced=(6, 12)).eval()
    for index in (6, 12):
        model.model.layers[index] = _load_candidate(paths[f'layer{index}'], index, model).eval()
    gate = nn.Linear(model.config.hidden_size, 1).eval()
    gate.load_state_dict(data['state'], strict=True)
    rows = []
    with torch.inference_mode():
        for text, names, expected_single in CASES:
            encoded = tokenizer(text, return_tensors='pt', return_offsets_mapping=True, add_special_tokens=False)
            offsets = encoded.pop('offset_mapping')[0].tolist()
            output = model.model(**{key: value.to('cuda') for key, value in encoded.items()},
                                 output_hidden_states=True, use_cache=False, return_dict=True)
            raw = output.hidden_states[1] if data['feature'] == 'early' else output.last_hidden_state
            feature = F.layer_norm(raw[0].float(), (model.config.hidden_size,)).cpu()
            scores = gate(feature).squeeze(-1).sigmoid().tolist()
            predicted = classify(scores, data['threshold'])
            character_spans = [[offsets[span[0]][0], offsets[span[-1]][1]] for span in predicted]
            expected_spans = locate(text, names)
            rows.append({'text': text, 'expected_single': expected_single, 'expected_spans': expected_spans,
                         'predicted_spans': character_spans, 'predicted_single': len(predicted) == 1,
                         'exact_single': expected_single and character_spans == expected_spans,
                         'false_single': not expected_single and len(predicted) == 1})
    summary = {'cases': len(rows), 'single_cases': sum(row['expected_single'] for row in rows),
               'single_exact': sum(row['exact_single'] for row in rows),
               'unsupported_cases': sum(not row['expected_single'] for row in rows),
               'unsupported_accepted_single': sum(row['false_single'] for row in rows)}
    if any(base.sha(path) != hashes[key] for key, path in paths.items()):
        raise ValueError('Protected input changed')
    result = {'summary': summary, 'rows': rows, 'source_sha256': hashes,
              'seconds': time.perf_counter() - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Hand-authored stress cases, small and not an independent dataset.',
                              'The probe only detects spans: it does not decide whether a query is permitted.',
                              'Repeated mention of one name is deliberately treated as unsupported.',
                              'Pronouns and implicit references are treated as unsupported, not resolved.',
                              'No identity lookup, actual routing, memory update, or generated answer.']}
    with OUT.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
