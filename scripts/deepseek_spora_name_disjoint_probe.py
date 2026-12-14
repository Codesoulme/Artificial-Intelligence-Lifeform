"""Small name-disjoint frozen-feature locator experiment, not a deployment."""
import hashlib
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
from scripts.deepseek_cluener_span_audit import labeled_names
from scripts.deepseek_spora_entity_span_probe import OUT as PRIOR
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.deepseek_spora_memory_answer_distill import OUTPUT as PAIR, _load_candidate
from scripts.deepseek_spora_name_disjoint_split import OUT as MANIFEST
from scripts.deepseek_spora_span_news_replay import assess, extract

OUT = ROOT / 'runs/deepseek-spora-name-disjoint-probe-20261116'
COUNTS = {'train': {'single': 80, 'multiple': 40, 'none': 40},
          'calibration': {'single': 24, 'multiple': 6, 'none': 24},
          'evaluation': {'single': 30, 'multiple': 15, 'none': 30}}


def select_rows(source, manifest):
    selected = {}
    for part, counts in COUNTS.items():
        groups = {key: [] for key in counts}
        for item in manifest['partitions'][part]:
            row = source[item['source_index']]
            text = row['text']
            digest = hashlib.sha256(text.encode('utf-8')).hexdigest()
            if digest != item['text_sha256']:
                raise ValueError('Manifest row digest mismatch')
            if not 8 <= len(text) <= 60:
                continue
            spans = labeled_names(row)
            group = 'none' if not spans else 'single' if len(spans) == 1 else 'multiple'
            groups[group].append({'text': text, 'spans': spans, 'group': group, 'digest': digest})
        selected[part] = []
        for group, count in counts.items():
            candidates = sorted(groups[group], key=lambda value: value['digest'])
            if len(candidates) < count:
                raise ValueError(f'Insufficient {part} {group} samples')
            selected[part].extend(candidates[:count])
    return selected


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
    prior_report = json.loads(paths['prior_report'].read_text(encoding='utf-8'))
    if (base.sha(paths['prior']) != prior_report['gate_sha256']
            or previous['source_sha256'] != {k: hashes[k] for k in ('base', 'layer6', 'layer12')}
            or previous['feature'] != 'final'):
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
    usable = [item for item in datasets['train'] if item['representable']]
    if not usable:
        raise ValueError('No representable training samples')
    x = torch.cat([item['features'] for item in usable])
    y = torch.tensor([label for item in usable for label in item['labels']], dtype=torch.float32)
    prior = nn.Linear(model.config.hidden_size, 1).eval()
    prior.load_state_dict(previous['state'], strict=True)
    candidate = nn.Linear(model.config.hidden_size, 1)
    optimizer = torch.optim.AdamW(candidate.parameters(), lr=0.0001, weight_decay=0.01)
    weight = ((len(y) - y.sum()) / y.sum().clamp_min(1)).clamp(max=10.)
    for _ in range(400):
        loss = F.binary_cross_entropy_with_logits(candidate(x).squeeze(-1), y, pos_weight=weight)
        if not torch.isfinite(loss):
            raise ValueError('Non-finite training loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    candidate.eval()
    probabilities = {}
    with torch.inference_mode():
        for part, items in datasets.items():
            probabilities[part] = {label: [head(item['features']).squeeze(-1).sigmoid().tolist() for item in items]
                                   for label, head in (('prior', prior), ('candidate', candidate))}
    values = probabilities['calibration']['candidate']
    thresholds = sorted({score for row in values for score in row}) + [math.nextafter(1., math.inf)]
    choices = []
    for threshold in thresholds:
        summary, _ = assess(datasets['calibration'], values, threshold)
        if summary['multiple']['single'] == 0 and summary['none']['single'] == 0:
            choices.append((summary['single']['exact'], threshold))
    if not choices:
        raise ValueError('No calibration threshold')
    _, threshold = max(choices)
    results = {}
    for part in ('calibration', 'evaluation'):
        results[part] = {}
        for label, head, cutoff in (('prior', 'prior', previous['threshold']),
                                    ('candidate_fixed', 'candidate', 0.5),
                                    ('candidate_strict', 'candidate', threshold)):
            summary, rows = assess(datasets[part], probabilities[part][head], cutoff)
            results[part][label] = {'summary': summary, 'rows': rows}
    if any(base.sha(path) != hashes[name] for name, path in paths.items()):
        raise ValueError('Protected source changed')
    OUT.mkdir()
    torch.save({'state': candidate.state_dict(), 'threshold': threshold, 'source_sha256': hashes}, OUT / 'head.pt')
    report = {'source_sha256': hashes, 'candidate_sha256': base.sha(OUT / 'head.pt'),
              'counts': {part: len(rows) for part, rows in selected.items()},
              'training_representable': len(usable), 'threshold': threshold, 'results': results,
              'seconds': time.perf_counter() - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Small news-domain experiment; name and text split only for this new training run.',
                              'Older prior head and base may have seen these data; this is not an independent benchmark.',
                              'Calibration includes only six multi-span examples; no identity or memory writes evaluated.',
                              'Labels may omit names; partial token overlaps are excluded only from training.',
                              'No held-out paraphrase, alias, homonym, conversation or real-world authorization evaluation.']}
    (OUT / 'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                     encoding='utf-8')
    print(json.dumps({'counts': report['counts'], 'training_representable': len(usable), 'threshold': threshold,
                      'summary': {part: {label: value['summary'] for label, value in data.items()}
                                  for part, data in results.items()}}), flush=True)


if __name__ == '__main__':
    main()
