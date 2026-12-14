"""Read-only CLUENER audit of experimental token and lookahead span probes.

Writes hashes and metrics only, not source text. This news-domain development
audit is not an independent benchmark or a conversational memory test.
"""
import hashlib
import json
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
from scripts.deepseek_cluener_span_audit import SOURCE, SOURCE_SHA, labeled_names, select_rows
from scripts.deepseek_cluener_locator_train import TRAIN, TRAIN_SHA
from scripts.deepseek_spora_entity_span_probe import OUT as PRIOR, classify
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.deepseek_spora_memory_answer_distill import OUTPUT as PAIR, _load_candidate
from scripts.deepseek_spora_span_lookahead_probe import OUT as LOOKAHEAD, lookahead

OUT = ROOT / 'runs/deepseek-spora-span-cluener-audit-20261116.json'
PREVIOUS = ROOT / 'runs/deepseek-spora-cluener-dual-span-audit-20261111.json'


def select_examples(source, train_texts, excluded):
    groups = {'single': [], 'multiple': [], 'none': []}
    seen = set()
    for index, row in enumerate(source):
        text = row.get('text')
        if not isinstance(text, str) or not 8 <= len(text) <= 60 or text in train_texts:
            continue
        digest = hashlib.sha256(text.encode('utf-8')).hexdigest()
        if digest in seen or digest in excluded:
            continue
        seen.add(digest)
        spans = labeled_names(row)
        if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
            continue
        group = 'none' if not spans else 'single' if len(spans) == 1 else 'multiple'
        groups[group].append({'source_index': index, 'text': text, 'spans': spans,
                              'text_sha256': digest, 'group': group})
    result = []
    for group, count in (('single', 30), ('multiple', 20), ('none', 20)):
        candidates = sorted(groups[group], key=lambda row: row['text_sha256'])
        if len(candidates) < count:
            raise ValueError('Insufficient fresh examples')
        result.extend(candidates[:count])
    return result


def char_mask(length, spans):
    result = torch.zeros(length, dtype=torch.bool)
    for left, right in spans:
        result[left:right] = True
    return result


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {'base': base.MODEL / 'model.safetensors', 'layer6': PAIR / 'layer-6.pt',
             'layer12': PAIR / 'layer-12.pt', 'source': SOURCE, 'train': TRAIN,
             'previous': PREVIOUS, 'prior': PRIOR / 'gate.pt', 'prior_report': PRIOR / 'result.json',
             'lookahead': LOOKAHEAD / 'gate.pt', 'lookahead_report': LOOKAHEAD / 'result.json'}
    hashes = {key: base.sha(path) for key, path in paths.items()}
    if hashes['base'] != base.WEIGHT_SHA or hashes['source'] != SOURCE_SHA or hashes['train'] != TRAIN_SHA:
        raise ValueError('Source provenance mismatch')
    prior_report = json.loads(paths['prior_report'].read_text(encoding='utf-8'))
    lookahead_report = json.loads(paths['lookahead_report'].read_text(encoding='utf-8'))
    prior = torch.load(paths['prior'], map_location='cpu', weights_only=True)
    candidate = torch.load(paths['lookahead'], map_location='cpu', weights_only=True)
    backbone = {key: hashes[key] for key in ('base', 'layer6', 'layer12')}
    if (hashes['prior'] != prior_report['gate_sha256'] or hashes['lookahead'] != lookahead_report['gate_sha256']
            or prior['source_sha256'] != backbone or prior['feature'] != 'final'
            or candidate['source_sha256'] != {**backbone, 'prior': hashes['prior'], 'prior_report': hashes['prior_report']}):
        raise ValueError('Probe provenance mismatch')
    source = parquet.read_table(SOURCE).to_pylist()
    first, _ = select_rows(source)
    previous = json.loads(PREVIOUS.read_text(encoding='utf-8'))
    excluded = {row['text_sha256'] for row in first} | {row['text_sha256'] for row in previous['rows']}
    train_texts = {row['text'] for row in parquet.read_table(TRAIN).to_pylist()}
    selected = select_examples(source, train_texts, excluded)
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    model = load_full_streamed(skip_replaced=(6, 12)).eval()
    for index in (6, 12):
        model.model.layers[index] = _load_candidate(paths[f'layer{index}'], index, model).eval()
    old_gate = nn.Linear(model.config.hidden_size, 1).eval()
    old_gate.load_state_dict(prior['state'], strict=True)
    new_gate = nn.Linear(model.config.hidden_size * 3, 1).eval()
    new_gate.load_state_dict(candidate['state'], strict=True)
    rows = []
    with torch.inference_mode():
        for i, item in enumerate(selected):
            encoded = tokenizer(item['text'], return_tensors='pt', return_offsets_mapping=True, add_special_tokens=False)
            offsets = encoded.pop('offset_mapping')[0].tolist()
            output = model.model(**{key: value.to('cuda') for key, value in encoded.items()}, use_cache=False, return_dict=True)
            hidden = output.last_hidden_state[0].float().cpu()
            scores = {'prior': old_gate(F.layer_norm(hidden, (hidden.shape[-1],))).squeeze(-1).sigmoid().tolist(),
                      'lookahead': new_gate(lookahead(hidden)).squeeze(-1).sigmoid().tolist()}
            gold = char_mask(len(item['text']), item['spans'])
            gold_tokens = [i for i, (left, right) in enumerate(offsets)
                           if any(left < end and right > start for start, end in item['spans'])]
            representable = char_mask(len(item['text']), [offsets[index] for index in gold_tokens])
            outcomes = {}
            for kind, threshold in (('prior', prior['threshold']), ('lookahead', candidate['threshold'])):
                predicted = classify(scores[kind], threshold)
                chars = char_mask(len(item['text']), [offsets[index] for group in predicted for index in group])
                outcomes[kind] = {'exact': bool(torch.equal(chars, gold)), 'single': len(predicted) == 1,
                                  'predicted_characters': int(chars.sum()), 'gold_characters': int(gold.sum()),
                                  'true_positive_characters': int((chars & gold).sum())}
            rows.append({'source_index': item['source_index'], 'text_sha256': item['text_sha256'],
                         'group': item['group'], 'representable': bool(torch.equal(representable, gold)),
                         'outcomes': outcomes})
            if (i + 1) % 20 == 0:
                print(json.dumps({'processed': i + 1, 'total': len(selected)}), flush=True)
    summary = {}
    for group in ('single', 'multiple', 'none'):
        selected_rows = [row for row in rows if row['group'] == group]
        summary[group] = {'cases': len(selected_rows), 'representable': sum(row['representable'] for row in selected_rows)}
        for kind in ('prior', 'lookahead'):
            predictions = [row['outcomes'][kind] for row in selected_rows]
            tp = sum(row['true_positive_characters'] for row in predictions)
            predicted = sum(row['predicted_characters'] for row in predictions)
            gold = sum(row['gold_characters'] for row in predictions)
            summary[group][kind] = {'exact': sum(row['exact'] for row in predictions),
                                    'single': sum(row['single'] for row in predictions),
                                    'character_precision': tp / predicted if predicted else None,
                                    'character_recall': tp / gold if gold else None}
    if any(base.sha(path) != hashes[key] for key, path in paths.items()):
        raise ValueError('Protected input changed')
    result = {'summary': summary, 'rows': rows, 'source_sha256': hashes,
              'seconds': time.perf_counter() - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['News-domain validation data, not natural questions or conversation.',
                              'Excludes two specific earlier audited subsets and exact train texts only; other prior use is possible.',
                              'Selection, thresholds and models are research development, not an independent benchmark.',
                              'Source may have incomplete labels, tokenizer boundary merges, and pretraining overlap.',
                              'A single contiguous prediction does not prove identity, intent, or correct memory routing.',
                              'No data text is redistributed; mirror license and original news rights were not independently verified.']}
    with OUT.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
