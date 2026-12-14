"""Train a frozen-feature name probe on local CLUENER plus synthetic replay.

This remains an offline research artifact. Dataset texts are not emitted in
the result; source news rights were not independently verified.
"""
import argparse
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
from scripts.deepseek_cluener_span_audit import SOURCE, SOURCE_SHA, labeled_names
from scripts.deepseek_spora_entity_span_probe import OUT as PRIOR, classify
from scripts.deepseek_spora_entity_span_stress import CASES as STRESS, locate
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.deepseek_spora_memory_answer_distill import OUTPUT as PAIR, _load_candidate
from scripts.deepseek_spora_span_cluener_audit import OUT as NEWS_AUDIT, char_mask
from spora.language_training import atomic_save

OUT = ROOT / 'runs/deepseek-spora-span-news-replay-20261116'
SEED = 78643


def select_training(source, validation_texts):
    groups = {'single': [], 'multiple': [], 'none': []}
    seen = set()
    for index, row in enumerate(source):
        text = row.get('text')
        if not isinstance(text, str) or not 8 <= len(text) <= 60 or text in validation_texts:
            continue
        digest = hashlib.sha256(text.encode('utf-8')).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        spans = labeled_names(row)
        if any(left[1] > right[0] for left, right in zip(spans, spans[1:])):
            continue
        group = 'none' if not spans else 'single' if len(spans) == 1 else 'multiple'
        groups[group].append({'source_index': index, 'text': text, 'spans': spans, 'group': group, 'digest': digest})
    train, cal = [], []
    for group, train_count, cal_count in (('single', 60, 20), ('multiple', 30, 10), ('none', 30, 10)):
        items = sorted(groups[group], key=lambda row: row['digest'])
        if len(items) < train_count + cal_count:
            raise ValueError('Insufficient annotated training examples')
        train.extend(items[:train_count])
        cal.extend(items[train_count:train_count + cal_count])
    return train, cal


def extract(model, tokenizer, rows):
    tokenizer.padding_side = 'right'
    output = []
    with torch.inference_mode():
        for start in range(0, len(rows), 8):
            batch = rows[start:start + 8]
            encoded = tokenizer([row['text'] for row in batch], return_tensors='pt', padding=True,
                                return_offsets_mapping=True, add_special_tokens=False)
            offsets = encoded.pop('offset_mapping')
            lengths = encoded['attention_mask'].sum(-1).tolist()
            result = model.model(**{key: value.to('cuda') for key, value in encoded.items()},
                                 use_cache=False, return_dict=True)
            hidden = F.layer_norm(result.last_hidden_state.float(), (model.config.hidden_size,)).cpu()
            for i, (row, length) in enumerate(zip(batch, lengths)):
                current_offsets = offsets[i, :length].tolist()
                labels = [any(left < end and right > begin for begin, end in row['spans'])
                          for left, right in current_offsets]
                gold = char_mask(len(row['text']), row['spans'])
                gold_tokens = char_mask(len(row['text']), [current_offsets[j] for j, flag in enumerate(labels) if flag])
                output.append({'features': hidden[i, :length].clone(), 'labels': labels,
                               'gold': gold, 'offsets': current_offsets, 'group': row['group'],
                               'representable': bool(torch.equal(gold, gold_tokens)),
                               'digest': row.get('digest')})
            if (start // 8 + 1) % 10 == 0:
                print(json.dumps({'prepared': start + len(batch), 'total': len(rows)}), flush=True)
    return output


def assess(items, probabilities, threshold):
    output = []
    for item, scores in zip(items, probabilities):
        selected = classify(scores, threshold)
        prediction = char_mask(len(item['gold']), [item['offsets'][index] for span in selected for index in span])
        output.append({'group': item['group'], 'digest': item['digest'], 'representable': item['representable'],
                       'exact': bool(torch.equal(prediction, item['gold'])), 'single': len(selected) == 1})
    summary = {}
    for group in sorted({item['group'] for item in output}):
        rows = [item for item in output if item['group'] == group]
        summary[group] = {'cases': len(rows), 'representable': sum(row['representable'] for row in rows),
                          'exact': sum(row['exact'] for row in rows), 'single': sum(row['single'] for row in rows)}
    return summary, output


def main(output=OUT):
    if output.exists():
        raise FileExistsError(output)
    started = time.perf_counter()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {'base': base.MODEL / 'model.safetensors', 'layer6': PAIR / 'layer-6.pt',
             'layer12': PAIR / 'layer-12.pt', 'train': TRAIN, 'validation': SOURCE,
             'prior': PRIOR / 'gate.pt', 'prior_report': PRIOR / 'result.json', 'audit': NEWS_AUDIT}
    hashes = {key: base.sha(path) for key, path in paths.items()}
    if hashes['base'] != base.WEIGHT_SHA or hashes['train'] != TRAIN_SHA or hashes['validation'] != SOURCE_SHA:
        raise ValueError('Data or base digest mismatch')
    prior_report = json.loads(paths['prior_report'].read_text(encoding='utf-8'))
    previous_audit = json.loads(paths['audit'].read_text(encoding='utf-8'))
    saved = torch.load(paths['prior'], map_location='cpu', weights_only=True)
    backbone = {key: hashes[key] for key in ('base', 'layer6', 'layer12')}
    if (hashes['prior'] != prior_report['gate_sha256'] or saved['source_sha256'] != backbone
            or saved['feature'] != 'final' or any(previous_audit['source_sha256'][key] != hashes[key]
                                                  for key in ('base', 'layer6', 'layer12', 'prior'))):
        raise ValueError('Probe or audit binding mismatch')
    source_train = parquet.read_table(TRAIN).to_pylist()
    source_val = parquet.read_table(SOURCE).to_pylist()
    training, calibration = select_training(source_train, {row['text'] for row in source_val})
    evaluation = []
    for row in previous_audit['rows']:
        source = source_val[row['source_index']]
        digest = hashlib.sha256(source['text'].encode('utf-8')).hexdigest()
        if digest != row['text_sha256']:
            raise ValueError('Prior audit row mismatch')
        evaluation.append({'text': source['text'], 'spans': labeled_names(source), 'group': row['group'], 'digest': digest})
    replay = [{'text': row['text'], 'spans': row['expected_spans'],
               'group': 'single' if row['entity_count'] == 1 else 'multiple'}
              for row in prior_report['training_examples']]
    stress = [{'text': text, 'spans': locate(text, names),
               'group': 'single' if single else 'unsupported'} for text, names, single in STRESS]
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    model = load_full_streamed(skip_replaced=(6, 12)).eval()
    for index in (6, 12):
        model.model.layers[index] = _load_candidate(paths[f'layer{index}'], index, model).eval()
    model.requires_grad_(False)
    datasets = {}
    for key, rows in (('train', training), ('cal', calibration), ('news', evaluation), ('replay', replay), ('stress', stress)):
        datasets[key] = extract(model, tokenizer, rows)
        print(json.dumps({'dataset': key, 'cases': len(rows)}), flush=True)
    news_fit = [item for item in datasets['train'] if item['representable']]
    if not news_fit:
        raise ValueError('No representable training examples')
    def tensors(items):
        return (torch.cat([item['features'] for item in items]),
                torch.tensor([label for item in items for label in item['labels']], dtype=torch.float32))
    news_x, news_y = tensors(news_fit)
    replay_x, replay_y = tensors(datasets['replay'])
    prior_gate = nn.Linear(model.config.hidden_size, 1).eval()
    prior_gate.load_state_dict(saved['state'], strict=True)
    candidate = nn.Linear(model.config.hidden_size, 1)
    candidate.load_state_dict(saved['state'], strict=True)
    with torch.no_grad():
        anchor_logits = prior_gate(replay_x).squeeze(-1)
    optimizer = torch.optim.AdamW(candidate.parameters(), lr=0.0005, weight_decay=0.001)
    def weighted_loss(logits, labels):
        weight = ((len(labels) - labels.sum()) / labels.sum().clamp_min(1)).clamp(max=10.)
        return F.binary_cross_entropy_with_logits(logits, labels, pos_weight=weight)
    for _ in range(400):
        replay_logits = candidate(replay_x).squeeze(-1)
        loss = (weighted_loss(candidate(news_x).squeeze(-1), news_y) + .5 * weighted_loss(replay_logits, replay_y)
                + .01 * F.mse_loss(replay_logits, anchor_logits))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    candidate.eval()
    probabilities = {}
    with torch.inference_mode():
        for name, items in datasets.items():
            probabilities[name] = {'prior': [prior_gate(item['features']).squeeze(-1).sigmoid().tolist() for item in items],
                                   'candidate': [candidate(item['features']).squeeze(-1).sigmoid().tolist() for item in items]}
    cal_values = probabilities['cal']['candidate']
    thresholds = sorted({score for item in cal_values for score in item}) + [math.nextafter(1., math.inf)]
    choices, tradeoffs = [], []
    for threshold in thresholds:
        summary, _ = assess(datasets['cal'], cal_values, threshold)
        false_single = summary['multiple']['single'] + summary['none']['single']
        tradeoffs.append((summary['single']['exact'] - 2 * false_single, threshold))
        if summary['multiple']['single'] == 0 and summary['none']['single'] == 0:
            choices.append((summary['single']['exact'], threshold))
    if not choices:
        raise ValueError('No candidate threshold')
    _, threshold = max(choices)
    _, tradeoff_threshold = max(tradeoffs)
    results = {}
    for name in ('cal', 'news', 'stress'):
        results[name] = {}
        for label, kind, limit in (('prior', 'prior', saved['threshold']),
                                   ('strict', 'candidate', threshold),
                                   ('tradeoff', 'candidate', tradeoff_threshold),
                                   ('fixed_half', 'candidate', .5)):
            summary, detail = assess(datasets[name], probabilities[name][kind], limit)
            results[name][label] = {'summary': summary, 'rows': detail}
    if any(base.sha(path) != hashes[key] for key, path in paths.items()):
        raise ValueError('Protected input changed')
    output.mkdir()
    gate_path = output / 'gate.pt'
    atomic_save({'format': 'spora-research-news-replay-span-v1', 'state': candidate.state_dict(),
                 'threshold': threshold, 'source_sha256': hashes}, gate_path)
    report = {'threshold': threshold, 'tradeoff_threshold': tradeoff_threshold,
              'results': results, 'source_sha256': hashes, 'gate_sha256': base.sha(gate_path),
              'counts': {'train_requested': len(training), 'train_representable': len(news_fit),
                         'calibration': len(calibration), 'replay': len(replay), 'news_eval': len(evaluation), 'stress': len(stress)},
              'train_hashes': [item['digest'] for item in training],
              'calibration_hashes': [item['digest'] for item in calibration],
              'seconds': time.perf_counter() - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Training and calibration are local CLUENER training split; exact validation texts excluded.',
                              'Validation cases and stress cases have been examined during development.',
                              'Threshold optimized for zero single predictions on calibration multiple and no-name cases.',
                              'Exploratory tradeoff selects single exact minus twice the false single count on calibration.',
                              'News labels can be incomplete; train and validation names or pretraining data may overlap.',
                              'Synthetic replay and stress do not represent natural dialogue or multiple speakers.',
                              'No memory read, identity binding, persistence or generated answer evaluated.',
                              'Mirror declares Apache-2.0; original news rights were not independently verified.']}
    with (output / 'result.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'counts': report['counts'], 'threshold': threshold, 'tradeoff_threshold': tradeoff_threshold,
                      'summary': {name: {kind: result['summary'] for kind, result in data.items()}
                                  for name, data in results.items()}}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    main(args.output)
