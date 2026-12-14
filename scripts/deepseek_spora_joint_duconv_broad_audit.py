"""Larger weak-label DuConv probe for frozen span candidates, no memory writes."""
import hashlib
import json
import sys
import time
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch
from torch import nn

from scripts import deepseek_local_baseline as base
from scripts import deepseek_spora_duconv_dev_identity_audit as dev
from scripts import deepseek_spora_duconv_span_audit as natural
from scripts import deepseek_spora_natural_span_adaptation as adaptation
from scripts import deepseek_spora_natural_span_test_audit as natural_test
from scripts.audit_p236_duconv import ARCHIVE, ARCHIVE_SHA, conversation_key
from scripts.deepseek_spora_entity_span_probe import OUT as PRIOR
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.deepseek_spora_joint_dialogue_replay import OUT as SYNTHETIC
from scripts.deepseek_spora_joint_duconv_replay import OUT as NATURAL
from scripts.deepseek_spora_joint_span_probe import SpanSelector, evaluate, pack
from scripts.deepseek_spora_memory_answer_distill import OUTPUT as PAIR, _load_candidate
from scripts.deepseek_spora_span_news_replay import assess, extract

OUT = ROOT / 'runs/deepseek-spora-joint-duconv-broad-audit-20261116.json'
COUNTS = {'single': 30, 'multiple': 20, 'none': 30}


def select(test_lines, excluded_docs, excluded_texts, excluded_names, count=None):
    groups = {'single': [], 'multiple': [], 'none': []}
    for line in test_lines:
        item = json.loads(line)
        history, response = item.get('history'), item.get('response')
        if not isinstance(history, list) or not all(isinstance(x, str) for x in history) or not isinstance(response, str):
            continue
        text = response.replace(' ', '')
        if not 8 <= len(text) <= 100 or text in excluded_texts or any(name in text for name in excluded_names):
            continue
        doc = conversation_key(history + [response])
        if doc in excluded_docs:
            continue
        names = natural.person_names(item.get('knowledge'))
        spans = sorted((i, i + len(name)) for name in names
                       for i in range(len(text)) if text.startswith(name, i))
        if any(left[1] > right[0] for left, right in zip(spans, spans[1:])):
            continue
        group = 'none' if not spans else 'single' if len(spans) == 1 else 'multiple'
        digest = hashlib.sha256(text.encode('utf-8')).hexdigest()
        rank = hashlib.sha256((doc + '\0' + text).encode('utf-8')).hexdigest()
        groups[group].append({'text': text, 'spans': spans, 'group': group, 'doc': doc,
                              'digest': digest, 'rank': rank})
    result, seen_docs, seen_texts = [], set(), set()
    for group in ('single', 'multiple', 'none'):
        required = COUNTS[group] if count is None else count
        chosen = 0
        for row in sorted(groups[group], key=lambda item: item['rank']):
            if row['doc'] in seen_docs or row['digest'] in seen_texts:
                continue
            result.append(row)
            seen_docs.add(row['doc'])
            seen_texts.add(row['digest'])
            chosen += 1
            if chosen == required:
                break
        if chosen != required:
            raise ValueError(f'Insufficient distinct {group} responses: {chosen}/{required}')
    return result


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {'base': base.MODEL / 'model.safetensors', 'layer6': PAIR / 'layer-6.pt',
             'layer12': PAIR / 'layer-12.pt', 'archive': ARCHIVE,
             'prior': PRIOR / 'gate.pt', 'prior_report': PRIOR / 'result.json',
             'synthetic': SYNTHETIC / 'head.pt', 'synthetic_report': SYNTHETIC / 'result.json',
             'natural': NATURAL / 'head.pt', 'natural_report': NATURAL / 'result.json'}
    hashes = {name: base.sha(path) for name, path in paths.items()}
    if hashes['base'] != base.WEIGHT_SHA or hashes['archive'] != ARCHIVE_SHA:
        raise ValueError('Source mismatch')
    saved = {name: torch.load(paths[name], map_location='cpu', weights_only=True)
             for name in ('prior', 'synthetic', 'natural')}
    reports = {name: json.loads(paths[name + '_report'].read_text(encoding='utf-8'))
               for name in ('prior', 'synthetic', 'natural')}
    if (hashes['prior'] != reports['prior']['gate_sha256']
            or hashes['synthetic'] != reports['synthetic']['head_sha256']
            or hashes['natural'] != reports['natural']['head_sha256']
            or saved['natural']['parent_sha256'] != hashes['synthetic']
            or any(saved['natural']['source_sha256'][key] != hashes[key] for key in ('base', 'layer6', 'layer12', 'archive'))):
        raise ValueError('Candidate provenance mismatch')
    reviewed_dev = dev.reviewed_sample(dev.select_sample())
    reviewed_test = natural_test.reviewed_sample(natural_test.select_sample())
    with ZipFile(ARCHIVE) as archive:
        train_lines = list(archive.open('DuConv/train.txt'))
        test_lines = list(archive.open('DuConv/test_1.txt'))
    training = adaptation.build_training(train_lines, reviewed_dev + reviewed_test)
    excluded_docs = {row['doc'] for row in training if row['doc']} | {row['doc'] for row in reviewed_dev + reviewed_test}
    excluded_texts = {row['question'] for row in training} | {row['text'] for row in reviewed_dev + reviewed_test}
    excluded_names = {row['subject'] for row in training if row['subject']}
    excluded_names |= {name for row in reviewed_dev + reviewed_test for name in row['names']}
    excluded_names |= {row['subject'] for row in reviewed_dev + reviewed_test if row['subject']}
    selected = select(test_lines, excluded_docs, excluded_texts, excluded_names)
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    model = load_full_streamed(skip_replaced=(6, 12)).eval()
    for index in (6, 12):
        model.model.layers[index] = _load_candidate(paths[f'layer{index}'], index, model).eval()
    model.requires_grad_(False)
    items = extract(model, tokenizer, selected)
    x, mask, _, _ = pack(items)
    results = {}
    with torch.inference_mode():
        prior = nn.Linear(model.config.hidden_size, 1).eval()
        prior.load_state_dict(saved['prior']['state'], strict=True)
        prior_scores = [prior(item['features']).squeeze(-1).sigmoid().tolist() for item in items]
        summary, detail = assess(items, prior_scores, saved['prior']['threshold'])
        results['prior'] = {'summary': summary, 'rows': detail}
        for name in ('synthetic', 'natural'):
            head = SpanSelector(model.config.hidden_size).eval()
            head.load_state_dict(saved[name]['state'], strict=True)
            summary, detail = evaluate(items, head(x, mask).softmax(-1), 0.)
            results[name] = {'summary': summary, 'rows': detail}
    if any(base.sha(path) != hashes[name] for name, path in paths.items()):
        raise ValueError('Protected input changed')
    result = {'results': results, 'source_sha256': hashes, 'counts': COUNTS,
              'seconds': time.perf_counter() - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Names and group labels inferred from knowledge triples, may be incomplete or incorrect.',
                              'Dataset source, annotation and pretraining overlap are not independently verified.',
                              'Excludes exact known training names/texts/documents, not aliases, paraphrases or untracked past experiments.',
                              'Name mentions are not necessarily memory subjects; no identity or memory writes evaluated.',
                              'Plain single-turn responses without chat templates or conversation context.',
                              'No raw source text is exported; upstream usage rights are not independently verified.']}
    with OUT.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({name: data['summary'] for name, data in results.items()}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
