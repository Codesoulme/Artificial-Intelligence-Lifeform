"""Read-only authored Chinese observation audit of a research span head."""
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch
from torch import nn

from scripts import deepseek_local_baseline as base
from scripts.deepseek_spora_entity_span_probe import OUT as PRIOR
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.deepseek_spora_joint_span_probe import OUT as JOINT, SpanSelector, evaluate, pack
from scripts.deepseek_spora_memory_answer_distill import OUTPUT as PAIR, _load_candidate
from scripts.deepseek_spora_span_news_replay import assess, extract

OUT = ROOT / 'runs/deepseek-spora-joint-span-dialogue-audit-20261116.json'
CASES = (
    ('single', '阿宁偏爱的饮料是豆浆。', ('阿宁',)),
    ('single', '小林子偏爱的饮料是咖啡。', ('小林子',)),
    ('single', '我记得小岚喜欢喝茉莉花茶。', ('小岚',)),
    ('single', '关于阿澄，他现在住在重庆。', ('阿澄',)),
    ('single', '刚刚我听说，宋雨晨喜欢橙汁。', ('宋雨晨',)),
    ('single', '请记一下：唐佳宁平常骑自行车上班。', ('唐佳宁',)),
    ('single', '程晓月说她以前在杭州工作。', ('程晓月',)),
    ('single', '据我所知，阿珂更喜欢绿茶。', ('阿珂',)),
    ('single', '今天小舟告诉我，他喜欢安静的地方。', ('小舟',)),
    ('single', '小舟舟最近开始学游泳。', ('小舟舟',)),
    ('single', '小舟的姐姐喜欢咖啡。', ('小舟',)),
    ('single', '李文青不喜欢下雨天。', ('李文青',)),
    ('multiple', '小岚喜欢茶，阿澄喜欢果汁。', ('小岚', '阿澄')),
    ('multiple', '宋雨晨和唐佳宁都是我的同学。', ('宋雨晨', '唐佳宁')),
    ('multiple', '程晓月住在杭州，李文青住在成都。', ('程晓月', '李文青')),
    ('multiple', '阿珂告诉小舟，今天会议取消了。', ('阿珂', '小舟')),
    ('multiple', '小舟和小舟舟是不同的人。', ('小舟', '小舟舟')),
    ('multiple', '小林子与阿宁都喜欢咖啡。', ('小林子', '阿宁')),
    ('multiple', '唐佳宁认识小岚，但不认识阿澄。', ('唐佳宁', '小岚', '阿澄')),
    ('multiple', '李文青以前喜欢茶，李文青现在喝水。', ('李文青', '李文青')),
    ('none', '我想喝一杯热茶。', ()),
    ('none', '今天的天气很凉快。', ()),
    ('none', '这个杯子是什么颜色？', ()),
    ('none', '她昨天说自己不想去。', ()),
    ('none', '请不要记住这句话。', ()),
    ('none', '如果明天有雨，就带上伞。', ()),
    ('none', '这是一件值得考虑的事情。', ()),
    ('none', '刚刚有人告诉我他们喜欢咖啡。', ()),
)


def prepare(cases):
    rows = []
    for group, text, names in cases:
        spans = []
        cursor = 0
        for name in names:
            start = text.find(name, cursor)
            if start < 0:
                raise ValueError('Name annotation not found in order')
            spans.append((start, start + len(name)))
            cursor = start + len(name)
        expected = 'none' if not spans else 'single' if len(spans) == 1 else 'multiple'
        if group != expected:
            raise ValueError('Group and annotations disagree')
        rows.append({'text': text, 'spans': spans, 'group': group,
                     'digest': hashlib.sha256(text.encode('utf-8')).hexdigest()})
    if len({row['digest'] for row in rows}) != len(rows):
        raise ValueError('Duplicate test text')
    return rows


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {'base': base.MODEL / 'model.safetensors', 'layer6': PAIR / 'layer-6.pt',
             'layer12': PAIR / 'layer-12.pt', 'prior': PRIOR / 'gate.pt',
             'prior_report': PRIOR / 'result.json', 'joint': JOINT / 'head.pt',
             'joint_report': JOINT / 'result.json'}
    hashes = {name: base.sha(path) for name, path in paths.items()}
    old_report = json.loads(paths['prior_report'].read_text(encoding='utf-8'))
    joint_report = json.loads(paths['joint_report'].read_text(encoding='utf-8'))
    saved = torch.load(paths['joint'], map_location='cpu', weights_only=True)
    old = torch.load(paths['prior'], map_location='cpu', weights_only=True)
    if (hashes['base'] != base.WEIGHT_SHA or hashes['prior'] != old_report['gate_sha256']
            or hashes['joint'] != joint_report['head_sha256']
            or any(saved['source_sha256'][key] != hashes[key] for key in ('base', 'layer6', 'layer12', 'prior'))):
        raise ValueError('Candidate provenance mismatch')
    rows = prepare(CASES)
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    model = load_full_streamed(skip_replaced=(6, 12)).eval()
    for index in (6, 12):
        model.model.layers[index] = _load_candidate(paths[f'layer{index}'], index, model).eval()
    model.requires_grad_(False)
    items = extract(model, tokenizer, rows)
    selector = SpanSelector(model.config.hidden_size).eval()
    selector.load_state_dict(saved['state'], strict=True)
    prior = nn.Linear(model.config.hidden_size, 1).eval()
    prior.load_state_dict(old['state'], strict=True)
    x, mask, _, _ = pack(items)
    with torch.inference_mode():
        probs = selector(x, mask).softmax(-1)
        old_probs = [prior(item['features']).squeeze(-1).sigmoid().tolist() for item in items]
    joint_summary, joint_rows = evaluate(items, probs, 0.)
    old_summary, old_rows = assess(items, old_probs, old['threshold'])
    for row, item, case in zip(joint_rows, items, rows):
        row.update({'text': case['text'], 'gold_spans': case['spans'], 'representable': item['representable']})
    if any(base.sha(path) != hashes[name] for name, path in paths.items()):
        raise ValueError('Protected input changed')
    result = {'summary': {'prior': old_summary, 'joint': joint_summary},
              'rows': {'prior': old_rows, 'joint': joint_rows}, 'source_sha256': hashes,
              'seconds': time.perf_counter() - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Hand-authored after prior results; not an independent production benchmark.',
                              'Two cases intentionally reuse previously examined names and sentence forms.',
                              'Text is fed without the chat template, unlike the natural-writing parser.',
                              'Some statements require pronoun, negation, relationship or identity interpretation not evaluated here.',
                              'No memory routing, write, refusal, persistence or model training is performed.']}
    with OUT.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(result['summary'], ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
