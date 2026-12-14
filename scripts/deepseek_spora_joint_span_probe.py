"""Offline joint start/end/abstain head on the name-disjoint sample."""
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import pyarrow.parquet as parquet
import torch
from torch import nn
from torch.nn import functional as F

from scripts import deepseek_local_baseline as base
from scripts.deepseek_cluener_locator_train import TRAIN, TRAIN_SHA
from scripts.deepseek_spora_entity_span_probe import OUT as PRIOR
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.deepseek_spora_memory_answer_distill import OUTPUT as PAIR, _load_candidate
from scripts.deepseek_spora_name_disjoint_probe import select_rows
from scripts.deepseek_spora_name_disjoint_split import OUT as MANIFEST
from scripts.deepseek_spora_span_news_replay import assess, extract

OUT = ROOT / 'runs/deepseek-spora-joint-name-disjoint-20261116'
MAX_SPAN = 12


class SpanSelector(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.start = nn.Linear(width, 1)
        self.end = nn.Linear(width, 1)
        self.abstain = nn.Linear(width, 1)

    def forward(self, features, mask):
        length = features.shape[1]
        start = self.start(features).squeeze(-1)
        end = self.end(features).squeeze(-1)
        indices = torch.arange(length, device=features.device)
        distance = indices[None, :] - indices[:, None]
        valid = ((distance >= 0) & (distance < MAX_SPAN))[None, :, :]
        valid = valid & mask[:, :, None] & mask[:, None, :]
        spans = (start[:, :, None] + end[:, None, :]).masked_fill(~valid, -1e9)
        pooled = (features * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        return torch.cat([self.abstain(pooled), spans.flatten(1)], dim=1)


def pack(items):
    length = max(item['features'].shape[0] for item in items)
    width = items[0]['features'].shape[-1]
    x = torch.zeros(len(items), length, width)
    mask = torch.zeros(len(items), length, dtype=torch.bool)
    targets = torch.zeros(len(items), dtype=torch.long)
    usable = torch.ones(len(items), dtype=torch.bool)
    for index, item in enumerate(items):
        n = item['features'].shape[0]
        x[index, :n] = item['features']
        mask[index, :n] = True
        if item['group'] == 'single':
            positions = [i for i, flag in enumerate(item['labels']) if flag]
            if (not item['representable'] or not positions
                    or positions[-1] - positions[0] + 1 != len(positions)
                    or len(positions) > MAX_SPAN):
                usable[index] = False
            else:
                targets[index] = 1 + positions[0] * length + positions[-1]
    return x, mask, targets, usable


def evaluate(items, probabilities, threshold):
    rows = []
    for item, probs in zip(items, probabilities):
        best = int(probs.argmax())
        accepted = best != 0 and float(probs[best]) >= threshold
        length = int(math.isqrt(len(probs) - 1))
        if length * length != len(probs) - 1:
            raise ValueError('Invalid span probability shape')
        predicted = torch.zeros(len(item['gold']), dtype=torch.bool)
        if accepted:
            start, end = divmod(best - 1, length)
            for left, right in item['offsets'][start:end + 1]:
                predicted[left:right] = True
        rows.append({'group': item['group'], 'digest': item['digest'], 'accepted': accepted,
                     'exact': bool(torch.equal(predicted, item['gold']))})
    summary = {}
    for group in ('single', 'multiple', 'none'):
        subset = [row for row in rows if row['group'] == group]
        summary[group] = {'cases': len(subset), 'accepted': sum(row['accepted'] for row in subset),
                          'exact': sum(row['exact'] for row in subset)}
    return summary, rows


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    started = time.perf_counter()
    torch.manual_seed(18763)
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {'base': base.MODEL / 'model.safetensors', 'layer6': PAIR / 'layer-6.pt',
             'layer12': PAIR / 'layer-12.pt', 'train': TRAIN, 'manifest': MANIFEST,
             'prior': PRIOR / 'gate.pt', 'prior_report': PRIOR / 'result.json'}
    hashes = {name: base.sha(path) for name, path in paths.items()}
    if hashes['base'] != base.WEIGHT_SHA or hashes['train'] != TRAIN_SHA:
        raise ValueError('Source digest mismatch')
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    if manifest['source_sha256'] != hashes['train']:
        raise ValueError('Manifest source mismatch')
    previous = torch.load(paths['prior'], map_location='cpu', weights_only=True)
    report = json.loads(paths['prior_report'].read_text(encoding='utf-8'))
    if (hashes['prior'] != report['gate_sha256'] or previous['feature'] != 'final'
            or previous['source_sha256'] != {k: hashes[k] for k in ('base', 'layer6', 'layer12')}):
        raise ValueError('Prior probe provenance mismatch')
    selected = select_rows(parquet.read_table(TRAIN).to_pylist(), manifest)
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    model = load_full_streamed(skip_replaced=(6, 12)).eval()
    for index in (6, 12):
        model.model.layers[index] = _load_candidate(paths[f'layer{index}'], index, model).eval()
    model.requires_grad_(False)
    datasets = {}
    for part, rows in selected.items():
        datasets[part] = extract(model, tokenizer, rows)
        print(json.dumps({'part': part, 'rows': len(rows)}), flush=True)
    x, mask, targets, usable = pack(datasets['train'])
    head = SpanSelector(model.config.hidden_size)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.0001, weight_decay=0.01)
    for _ in range(200):
        loss = F.cross_entropy(head(x[usable], mask[usable]), targets[usable])
        if not torch.isfinite(loss):
            raise ValueError('Non-finite loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    head.eval()
    prior = nn.Linear(model.config.hidden_size, 1).eval()
    prior.load_state_dict(previous['state'], strict=True)
    probabilities = {}
    prior_probabilities = {}
    with torch.inference_mode():
        for part in ('calibration', 'evaluation'):
            a, b, _, _ = pack(datasets[part])
            probabilities[part] = head(a, b).softmax(-1)
            prior_probabilities[part] = [prior(item['features']).squeeze(-1).sigmoid().tolist()
                                         for item in datasets[part]]
    cal = probabilities['calibration']
    candidates = sorted({float(row.max()) for row in cal}) + [math.nextafter(1., math.inf)]
    choices = []
    for threshold in candidates:
        summary, _ = evaluate(datasets['calibration'], cal, threshold)
        if summary['none']['accepted'] == 0 and summary['multiple']['accepted'] == 0:
            choices.append((summary['single']['exact'], threshold))
    if not choices:
        raise ValueError('No strict calibration threshold')
    _, strict = max(choices)
    results = {}
    for part in ('calibration', 'evaluation'):
        prior_summary, prior_rows = assess(datasets[part], prior_probabilities[part], previous['threshold'])
        results[part] = {'prior': {'summary': prior_summary, 'rows': prior_rows}}
        for label, threshold in (('natural', 0.), ('strict', strict)):
            summary, rows = evaluate(datasets[part], probabilities[part], threshold)
            results[part][label] = {'summary': summary, 'rows': rows}
    if any(base.sha(path) != hashes[name] for name, path in paths.items()):
        raise ValueError('Protected source changed')
    OUT.mkdir()
    torch.save({'state': head.state_dict(), 'max_span': MAX_SPAN, 'source_sha256': hashes}, OUT / 'head.pt')
    result = {'source_sha256': hashes, 'head_sha256': base.sha(OUT / 'head.pt'),
              'strict_threshold': strict, 'training_usable': int(usable.sum()), 'results': results,
              'seconds': time.perf_counter() - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['The same inspected small news sample was used for earlier development.',
                              'Multiple marked spans are conservatively treated as abstention, not identity resolution.',
                              'Only six multiple-span calibration examples; source annotations may omit names.',
                              'No real writes, identity verification, alias, dialogue or independent acceptance test.']}
    (OUT / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                     encoding='utf-8')
    print(json.dumps({'strict_threshold': strict, 'training_usable': int(usable.sum()),
                      'summary': {part: {name: value['summary'] for name, value in data.items()}
                                  for part, data in results.items()}}), flush=True)


if __name__ == '__main__':
    main()
