"""Weakly supervised DuConv replay with frozen DeepSeek/SPORA features."""
import hashlib
import json
import sys
import time
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import pyarrow.parquet as parquet
import torch
from torch.nn import functional as F

from scripts import deepseek_local_baseline as base
from scripts import deepseek_spora_duconv_dev_identity_audit as dev
from scripts import deepseek_spora_natural_span_adaptation as adaptation
from scripts import deepseek_spora_natural_span_test_audit as natural_test
from scripts.audit_p236_duconv import ARCHIVE, ARCHIVE_SHA
from scripts.deepseek_cluener_locator_train import TRAIN, TRAIN_SHA
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.deepseek_spora_joint_dialogue_replay import OUT as PARENT
from scripts.deepseek_spora_joint_duconv_audit import convert
from scripts.deepseek_spora_joint_span_dialogue_audit import CASES, prepare
from scripts.deepseek_spora_joint_span_probe import SpanSelector, evaluate, pack
from scripts.deepseek_spora_memory_answer_distill import OUTPUT as PAIR, _load_candidate
from scripts.deepseek_spora_name_disjoint_probe import select_rows
from scripts.deepseek_spora_name_disjoint_split import OUT as MANIFEST
from scripts.deepseek_spora_span_news_replay import extract

OUT = ROOT / 'runs/deepseek-spora-joint-duconv-replay-20261116'


def convert_training(records, evaluation_texts):
    rows = []
    for item in records:
        text, subject = item['question'], item['subject']
        group = {'weak_single': 'single', 'weak_multiple': 'multiple', 'synthetic_none': 'none'}[item['group']]
        spans = []
        if group == 'single':
            if not subject or text.count(subject) != 1:
                raise ValueError('Invalid weak subject')
            start = text.index(subject)
            spans = [(start, start + len(subject))]
        elif subject is not None:
            raise ValueError('Unexpected subject in abstention training')
        if text in evaluation_texts:
            raise ValueError('Training text overlaps evaluation')
        rows.append({'text': text, 'spans': spans, 'group': group,
                     'digest': hashlib.sha256(text.encode('utf-8')).hexdigest()})
    if len({row['digest'] for row in rows}) != len(rows):
        raise ValueError('Duplicate training texts')
    return rows


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    started = time.perf_counter()
    torch.manual_seed(77631)
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {'base': base.MODEL / 'model.safetensors', 'layer6': PAIR / 'layer-6.pt',
             'layer12': PAIR / 'layer-12.pt', 'train': TRAIN, 'manifest': MANIFEST,
             'archive': ARCHIVE, 'parent': PARENT / 'head.pt', 'parent_report': PARENT / 'result.json'}
    hashes = {name: base.sha(path) for name, path in paths.items()}
    parent_report = json.loads(paths['parent_report'].read_text(encoding='utf-8'))
    parent = torch.load(paths['parent'], map_location='cpu', weights_only=True)
    if (hashes['base'] != base.WEIGHT_SHA or hashes['train'] != TRAIN_SHA or hashes['archive'] != ARCHIVE_SHA
            or hashes['parent'] != parent_report['head_sha256']
            or any(parent['source_sha256'][key] != hashes[key] for key in ('base', 'layer6', 'layer12', 'train', 'manifest'))):
        raise ValueError('Source provenance mismatch')
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    if manifest['source_sha256'] != hashes['train']:
        raise ValueError('Manifest source mismatch')
    reviewed_dev = dev.reviewed_sample(dev.select_sample())
    reviewed_test = natural_test.reviewed_sample(natural_test.select_sample())
    with ZipFile(ARCHIVE) as archive:
        lines = list(archive.open('DuConv/train.txt'))
    training = adaptation.build_training(lines, reviewed_dev + reviewed_test)
    duconv_eval = convert(reviewed_test)
    dialogue_eval = prepare(CASES)
    news = select_rows(parquet.read_table(TRAIN).to_pylist(), manifest)
    training_rows = convert_training(training, {row['text'] for row in duconv_eval + dialogue_eval + news['evaluation']})
    groups = {'news_train': news['train'], 'duconv_train': training_rows,
              'news_eval': news['evaluation'], 'dialogue_eval': dialogue_eval, 'duconv_eval': duconv_eval}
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
    text_x, text_mask, text_y, text_ok = pack(data['duconv_train'])
    original = SpanSelector(model.config.hidden_size).eval()
    original.load_state_dict(parent['state'], strict=True)
    candidate = SpanSelector(model.config.hidden_size)
    candidate.load_state_dict(parent['state'], strict=True)
    optimizer = torch.optim.AdamW(candidate.parameters(), lr=0.00005, weight_decay=0.01)
    for _ in range(160):
        loss = (F.cross_entropy(candidate(news_x[news_ok], news_mask[news_ok]), news_y[news_ok])
                + F.cross_entropy(candidate(text_x[text_ok], text_mask[text_ok]), text_y[text_ok])) / 2
        if not torch.isfinite(loss):
            raise ValueError('Non-finite loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    candidate.eval()
    results = {}
    with torch.inference_mode():
        for part in ('news_eval', 'dialogue_eval', 'duconv_eval'):
            x, mask, _, _ = pack(data[part])
            results[part] = {}
            for label, head in (('parent', original), ('candidate', candidate)):
                summary, rows = evaluate(data[part], head(x, mask).softmax(-1), 0.)
                if part == 'duconv_eval':
                    summary['multiple'].pop('exact')
                    for row in rows:
                        if row['group'] == 'multiple':
                            row.pop('exact')
                results[part][label] = {'summary': summary, 'rows': rows}
    if any(base.sha(path) != hashes[name] for name, path in paths.items()):
        raise ValueError('Protected input changed')
    OUT.mkdir()
    torch.save({'state': candidate.state_dict(), 'parent_sha256': hashes['parent'],
                'source_sha256': hashes}, OUT / 'head.pt')
    result = {'source_sha256': hashes, 'head_sha256': base.sha(OUT / 'head.pt'),
              'counts': {part: len(rows) for part, rows in groups.items()},
              'training_groups': {group: sum(row['group'] == group for row in training_rows)
                                  for group in ('single', 'multiple', 'none')},
              'usable': {'news': int(news_ok.sum()), 'duconv': int(text_ok.sum())},
              'train_hashes': [row['digest'] for row in training_rows],
              'results': results, 'seconds': time.perf_counter() - started,
              'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['DuConv labels use knowledge-derived weak hints and may omit names.',
                              'Evaluated test replies and development names were inspected before training.',
                              'Exact held names/text excluded, but aliases, partial overlaps and pretraining leakage remain possible.',
                              'Multi-person replies lack exact name spans; only selection is assessed.',
                              'No chat-template, identity validation, memory write or real-world safety evaluation.']}
    (OUT / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                     encoding='utf-8')
    print(json.dumps({'counts': result['counts'], 'usable': result['usable'],
                      'training_groups': result['training_groups'],
                      'summary': {part: {name: value['summary'] for name, value in data.items()}
                                  for part, data in results.items()}}), flush=True)


if __name__ == '__main__':
    main()
