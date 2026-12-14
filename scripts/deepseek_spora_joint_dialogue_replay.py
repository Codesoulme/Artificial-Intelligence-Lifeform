"""Continue a frozen-feature span head with synthetic dialogue and news replay."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import pyarrow.parquet as parquet
import torch
from torch.nn import functional as F

from scripts import deepseek_local_baseline as base
from scripts.deepseek_cluener_locator_train import TRAIN, TRAIN_SHA
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.deepseek_spora_joint_span_dialogue_audit import CASES, prepare
from scripts.deepseek_spora_joint_span_probe import OUT as PARENT, SpanSelector, evaluate, pack
from scripts.deepseek_spora_memory_answer_distill import OUTPUT as PAIR, _load_candidate
from scripts.deepseek_spora_name_disjoint_probe import select_rows
from scripts.deepseek_spora_name_disjoint_split import OUT as MANIFEST
from scripts.deepseek_spora_span_news_replay import extract

OUT = ROOT / 'runs/deepseek-spora-joint-dialogue-replay-20261116'
NAMES = ('小秋', '阿榆', '周晓凡', '叶清和', '沈佳禾', '胡明宇',
         '苏以安', '郑文溪', '罗景川', '许清远', '梁知夏', '温思齐')
SINGLE = ('{a}最爱喝酸梅汤。', '听说{a}最近搬到苏州了。',
          '我记得{a}不喜欢热牛奶。', '请记住，{a}平时走路去学校。',
          '关于{a}，她以前住在武汉。')
MULTIPLE = ('{a}喜欢茶，{b}喜欢牛奶。', '{a}和{b}周末一起去了图书馆。',
            '{a}告诉{b}，明天不上课。')
NONE = ('我昨天喝了一杯豆浆。', '她喜欢晚上听音乐。', '明天可能会降温。',
        '请把这件事暂时放下。', '那个地方以前很安静。', '他不想吃苹果。',
        '我们下周再继续讨论。', '已经有人把窗户关上了。', '这本书放在桌子上。',
        '如果下雪，就早点出门。', '以前我喜欢散步。', '谁可以帮我拿一下水？')


def synthetic_rows():
    cases = []
    for name in NAMES:
        for template in SINGLE:
            cases.append(('single', template.format(a=name), (name,)))
    for index, name in enumerate(NAMES):
        other = NAMES[(index + 1) % len(NAMES)]
        for template in MULTIPLE:
            cases.append(('multiple', template.format(a=name, b=other), (name, other)))
    cases.extend(('none', text, ()) for text in NONE)
    rows = prepare(cases)
    audit = prepare(CASES)
    if {row['digest'] for row in rows} & {row['digest'] for row in audit}:
        raise ValueError('Synthetic text overlaps audit')
    if any(name in row['text'] for name in NAMES for row in audit):
        raise ValueError('Synthetic name appears in audit')
    return rows


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    started = time.perf_counter()
    torch.manual_seed(10943)
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {'base': base.MODEL / 'model.safetensors', 'layer6': PAIR / 'layer-6.pt',
             'layer12': PAIR / 'layer-12.pt', 'train': TRAIN, 'manifest': MANIFEST,
             'parent': PARENT / 'head.pt', 'parent_report': PARENT / 'result.json'}
    hashes = {name: base.sha(path) for name, path in paths.items()}
    parent_report = json.loads(paths['parent_report'].read_text(encoding='utf-8'))
    parent = torch.load(paths['parent'], map_location='cpu', weights_only=True)
    if (hashes['base'] != base.WEIGHT_SHA or hashes['train'] != TRAIN_SHA
            or hashes['parent'] != parent_report['head_sha256']
            or any(parent['source_sha256'][key] != hashes[key] for key in ('base', 'layer6', 'layer12', 'train', 'manifest'))):
        raise ValueError('Source provenance mismatch')
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    if manifest['source_sha256'] != hashes['train']:
        raise ValueError('Manifest source mismatch')
    selected = select_rows(parquet.read_table(TRAIN).to_pylist(), manifest)
    groups = {'news_train': selected['train'], 'synthetic': synthetic_rows(),
              'news_eval': selected['evaluation'], 'dialogue_audit': prepare(CASES)}
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    model = load_full_streamed(skip_replaced=(6, 12)).eval()
    for index in (6, 12):
        model.model.layers[index] = _load_candidate(paths[f'layer{index}'], index, model).eval()
    model.requires_grad_(False)
    data = {}
    for part, rows in groups.items():
        data[part] = extract(model, tokenizer, rows)
        print(json.dumps({'part': part, 'rows': len(rows)}), flush=True)
    news_x, news_mask, news_y, news_ok = pack(data['news_train'])
    syn_x, syn_mask, syn_y, syn_ok = pack(data['synthetic'])
    original = SpanSelector(model.config.hidden_size).eval()
    original.load_state_dict(parent['state'], strict=True)
    candidate = SpanSelector(model.config.hidden_size)
    candidate.load_state_dict(parent['state'], strict=True)
    optimizer = torch.optim.AdamW(candidate.parameters(), lr=0.00005, weight_decay=0.01)
    for _ in range(160):
        loss = (F.cross_entropy(candidate(news_x[news_ok], news_mask[news_ok]), news_y[news_ok])
                + F.cross_entropy(candidate(syn_x[syn_ok], syn_mask[syn_ok]), syn_y[syn_ok])) / 2
        if not torch.isfinite(loss):
            raise ValueError('Non-finite loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    candidate.eval()
    results = {}
    with torch.inference_mode():
        for part in ('news_eval', 'dialogue_audit'):
            x, mask, _, _ = pack(data[part])
            results[part] = {}
            for label, head in (('parent', original), ('replay', candidate)):
                summary, rows = evaluate(data[part], head(x, mask).softmax(-1), 0.)
                results[part][label] = {'summary': summary, 'rows': rows}
    if any(base.sha(path) != hashes[name] for name, path in paths.items()):
        raise ValueError('Protected input changed')
    OUT.mkdir()
    torch.save({'state': candidate.state_dict(), 'parent_sha256': hashes['parent'],
                'source_sha256': hashes}, OUT / 'head.pt')
    result = {'source_sha256': hashes, 'head_sha256': base.sha(OUT / 'head.pt'),
              'counts': {part: len(rows) for part, rows in groups.items()},
              'usable': {'news': int(news_ok.sum()), 'synthetic': int(syn_ok.sum())},
              'results': results, 'seconds': time.perf_counter() - started,
              'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Synthetic templates are limited; held-out dialogue was inspected before training.',
                              'No exact synthetic names or texts appear in the dialogue audit; similar phrasing remains.',
                              'News evaluation was already inspected and may be in base pretraining.',
                              'Multiple named spans train abstention, not identity resolution.',
                              'No chat-template, identity verification, memory writing or persistence evaluation.']}
    (OUT / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                     encoding='utf-8')
    print(json.dumps({'counts': result['counts'], 'usable': result['usable'],
                      'summary': {part: {name: value['summary'] for name, value in data.items()}
                                  for part, data in results.items()}}), flush=True)


if __name__ == '__main__':
    main()
