"""Audit two research locators and their agreement on additional news text."""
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
from scripts.deepseek_cluener_span_audit import SOURCE, SOURCE_SHA, select_rows
from scripts.deepseek_cluener_locator_train import TRAIN, TRAIN_SHA
from scripts.deepseek_spora_entity_span_probe import OUT as PRIOR, classify
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.deepseek_spora_memory_answer_distill import OUTPUT as PAIR, _load_candidate
from scripts.deepseek_spora_span_cluener_audit import OUT as AUDIT, PREVIOUS, char_mask, select_examples

NEWS = ROOT / 'runs/deepseek-spora-span-news-replay-tradeoff-20261116'
OUT = ROOT / 'runs/deepseek-spora-span-consensus-news-audit-20261116.json'


def agreed_single(first, second):
    """Return a span only if both heads independently select the same span."""
    return first[0] if len(first) == 1 and len(second) == 1 and first[0] == second[0] else []


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {'base': base.MODEL / 'model.safetensors', 'layer6': PAIR / 'layer-6.pt',
             'layer12': PAIR / 'layer-12.pt', 'train': TRAIN, 'validation': SOURCE,
             'previous': PREVIOUS, 'audit': AUDIT, 'prior': PRIOR / 'gate.pt',
             'prior_report': PRIOR / 'result.json', 'news': NEWS / 'gate.pt',
             'news_report': NEWS / 'result.json'}
    hashes = {key: base.sha(path) for key, path in paths.items()}
    if hashes['base'] != base.WEIGHT_SHA or hashes['train'] != TRAIN_SHA or hashes['validation'] != SOURCE_SHA:
        raise ValueError('Source digest mismatch')
    prior_report = json.loads(paths['prior_report'].read_text(encoding='utf-8'))
    news_report = json.loads(paths['news_report'].read_text(encoding='utf-8'))
    prior = torch.load(paths['prior'], map_location='cpu', weights_only=True)
    news = torch.load(paths['news'], map_location='cpu', weights_only=True)
    backbone = {key: hashes[key] for key in ('base', 'layer6', 'layer12')}
    expected_news = {key: hashes[key] for key in ('base', 'layer6', 'layer12', 'train', 'validation', 'prior', 'prior_report', 'audit')}
    if (hashes['prior'] != prior_report['gate_sha256'] or prior['source_sha256'] != backbone
            or hashes['news'] != news_report['gate_sha256'] or news['source_sha256'] != expected_news
            or news['format'] != 'spora-research-news-replay-span-v1'):
        raise ValueError('Probe provenance mismatch')
    source = parquet.read_table(SOURCE).to_pylist()
    initial, _ = select_rows(source)
    previous = json.loads(PREVIOUS.read_text(encoding='utf-8'))
    audit = json.loads(AUDIT.read_text(encoding='utf-8'))
    excluded = ({row['text_sha256'] for row in initial} | {row['text_sha256'] for row in previous['rows']}
                | {row['text_sha256'] for row in audit['rows']})
    train_texts = {row['text'] for row in parquet.read_table(TRAIN).to_pylist()}
    selected = select_examples(source, train_texts, excluded)
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    model = load_full_streamed(skip_replaced=(6, 12)).eval()
    for index in (6, 12):
        model.model.layers[index] = _load_candidate(paths[f'layer{index}'], index, model).eval()
    gates = {}
    for label, saved in (('prior', prior), ('news', news)):
        gates[label] = nn.Linear(model.config.hidden_size, 1).eval()
        gates[label].load_state_dict(saved['state'], strict=True)
    rows = []
    with torch.inference_mode():
        for index, item in enumerate(selected):
            encoded = tokenizer(item['text'], return_tensors='pt', return_offsets_mapping=True, add_special_tokens=False)
            offsets = encoded.pop('offset_mapping')[0].tolist()
            output = model.model(**{key: value.to('cuda') for key, value in encoded.items()}, use_cache=False, return_dict=True)
            hidden = F.layer_norm(output.last_hidden_state[0].float(), (model.config.hidden_size,)).cpu()
            prior_scores = gates['prior'](hidden).squeeze(-1).sigmoid().tolist()
            news_scores = gates['news'](hidden).squeeze(-1).sigmoid().tolist()
            first = classify(prior_scores, prior['threshold'])
            second = classify(news_scores, news_report['tradeoff_threshold'])
            both = agreed_single(first, second)
            gold = char_mask(len(item['text']), item['spans'])
            outcomes = {}
            for label, selected_tokens in (('prior', first[0] if len(first) == 1 else []),
                                           ('news', second[0] if len(second) == 1 else []),
                                           ('consensus', both)):
                predicted = char_mask(len(item['text']), [offsets[i] for i in selected_tokens])
                outcomes[label] = {'accepted': bool(selected_tokens),
                                   'exact_name': bool(selected_tokens and torch.equal(predicted, gold))}
            rows.append({'group': item['group'], 'source_index': item['source_index'],
                         'text_sha256': item['text_sha256'], 'outcomes': outcomes})
            if (index + 1) % 20 == 0:
                print(json.dumps({'processed': index + 1, 'total': len(selected)}), flush=True)
    summary = {}
    for group in ('single', 'multiple', 'none'):
        subset = [row for row in rows if row['group'] == group]
        summary[group] = {'cases': len(subset)}
        for label in ('prior', 'news', 'consensus'):
            summary[group][label] = {'accepted': sum(row['outcomes'][label]['accepted'] for row in subset),
                                     'exact_name': sum(row['outcomes'][label]['exact_name'] for row in subset)}
    if any(base.sha(path) != hashes[key] for key, path in paths.items()):
        raise ValueError('Protected input changed')
    report = {'summary': summary, 'rows': rows, 'source_sha256': hashes,
              'news_threshold': news_report['tradeoff_threshold'], 'prior_threshold': prior['threshold'],
              'seconds': time.perf_counter() - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['News annotations and token offsets; not questions or conversational memory.',
                              'Excludes three earlier selected sets and exact training text, but other prior exposure is possible.',
                              'Prior and news probes share model features and initialization; errors are not independent.',
                              'Agreement does not detect shared truncation or establish identity, intent, or truth.',
                              'Thresholds were selected on small development samples, not this audit.',
                              'No durable memory, user identity lookup or generated response.',
                              'Mirror declares Apache-2.0; original news rights not independently verified.']}
    with OUT.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
