"""Isolated natural-dialogue replay for the runtime's two-layer span features."""
import json
import sys
import tempfile
import time
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import pyarrow.parquet as parquet
import torch
from torch.nn import functional as F

from scripts import deepseek_spora_runtime_chat as runtime
from scripts import deepseek_spora_duconv_dev_identity_audit as dev
from scripts import deepseek_spora_natural_span_adaptation as adaptation
from scripts import deepseek_spora_natural_span_test_audit as natural_test
from scripts.audit_duie_subject_relations import SOURCE as DUIE, SOURCE_SHA as DUIE_SHA
from scripts.audit_p236_duconv import ARCHIVE, ARCHIVE_SHA
from scripts.deepseek_cluener_locator_train import TRAIN, TRAIN_SHA
from scripts.deepseek_cluener_span_audit import SOURCE as CLUE, SOURCE_SHA as CLUE_SHA
from scripts.deepseek_spora_general_subject_locator import extract, pack
from scripts.deepseek_spora_interleaved_natural_transaction import HEADS, SOURCE, source_paths
from scripts.deepseek_spora_joint_dialogue_replay import NONE
from scripts.deepseek_spora_joint_duconv_broad_audit import OUT as PRIOR_AUDIT, select
from scripts.deepseek_spora_joint_duconv_replay import convert_training
from scripts.deepseek_spora_joint_span_probe import SpanSelector
from scripts.deepseek_spora_near_name_duconv_audit import boundary_error, convert
from scripts.deepseek_spora_near_name_replay import (TRAIN_NAMES, TRAIN_TEMPLATES, HELD_NAMES,
                                                    HELD_TEMPLATES, paired_rows, score)
from scripts.deepseek_spora_subject_span_type_probe import prepare_duie
from scripts.deepseek_spora_subject_type_cluener_audit import select as select_clue
from scripts.deepseek_spora_subject_type_news_replay import select_train

PARENT = ROOT / 'runs/deepseek-spora-near-name-diverse-20261116'
OUT = ROOT / 'runs/deepseek-spora-runtime-natural-replay-20261116'


def check_disjoint(training, evaluation):
    train_texts = {row['text'] for row in training}
    eval_texts = {row['text'] for row in evaluation}
    if train_texts & eval_texts:
        raise ValueError('Training and evaluation text overlap')
    if len(train_texts) != len(training):
        raise ValueError('Duplicate training text')


def summarize_dialogue(head, items):
    x, mask, _, _ = pack(items)
    with torch.inference_mode():
        choices = head(x, mask).argmax(-1).tolist()
    from scripts.deepseek_spora_natural_write_span_diagnostic import selected_text
    details = []
    for item, choice in zip(items, choices):
        row = item['row']
        selected = torch.zeros(len(item['mask']), dtype=torch.bool)
        if choice:
            left, right = divmod(choice - 1, x.shape[1])
            if right >= len(selected):
                raise ValueError('Selected padding')
            selected[left:right + 1] = True
        actual = selected_text(row['text'], selected, item['offsets'], item['start']) if choice else None
        expected = row['text'][row['left']:row['right']] if row['group'] == 'single' else None
        details.append({'group': row['group'], 'digest': row['digest'],
                        'selected': actual is not None,
                        'boundary': boundary_error(actual, expected) if expected is not None else None})
    summary = {}
    for group in ('single', 'multiple', 'none'):
        rows = [row for row in details if row['group'] == group]
        summary[group] = {'cases': len(rows), 'selected': sum(row['selected'] for row in rows)}
        if group == 'single':
            summary[group]['boundaries'] = {kind: sum(row['boundary'] == kind for row in rows)
                                            for kind in ('exact', 'abstained', 'partial', 'overextended', 'other')}
    return {'summary': summary, 'rows': details}


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    started = time.perf_counter()
    torch.manual_seed(96341)
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {**source_paths(), 'archive': ARCHIVE, 'train_data': TRAIN, 'clue': CLUE,
             'duie': DUIE, 'prior_audit': PRIOR_AUDIT, 'parent': PARENT / 'head.pt',
             'parent_report': PARENT / 'result.json'}
    hashes = {name: runtime.sha(path) for name, path in paths.items()}
    saved = torch.load(paths['parent'], map_location='cpu', weights_only=True)
    report = json.loads(paths['parent_report'].read_text(encoding='utf-8'))
    if (hashes['base'] != runtime.WEIGHT_SHA or hashes['archive'] != ARCHIVE_SHA
            or hashes['train_data'] != TRAIN_SHA or hashes['clue'] != CLUE_SHA
            or hashes['duie'] != DUIE_SHA or hashes['parent'] != report['head_sha256']
            or any(saved['source_sha256'][name] != hashes[name] for name in source_paths())):
        raise ValueError('Source provenance mismatch')
    reviewed = dev.reviewed_sample(dev.select_sample()) + natural_test.reviewed_sample(natural_test.select_sample())
    with ZipFile(ARCHIVE) as archive:
        train_lines = list(archive.open('DuConv/train.txt'))
        test_lines = list(archive.open('DuConv/test_1.txt'))
    training = adaptation.build_training(train_lines, reviewed)
    excluded_docs = {row['doc'] for row in training if row['doc']} | {row['doc'] for row in reviewed}
    excluded_texts = {row['question'] for row in training} | {row['text'] for row in reviewed}
    excluded_names = {row['subject'] for row in training if row['subject']}
    excluded_names |= {name for row in reviewed for name in row['names']}
    excluded_names |= {row['subject'] for row in reviewed if row['subject']}
    dialogue_eval = select(test_lines, excluded_docs, excluded_texts, excluded_names)
    prior = json.loads(paths['prior_audit'].read_text(encoding='utf-8'))
    if [row['digest'] for row in dialogue_eval] != [row['digest'] for row in prior['results']['prior']['rows']]:
        raise ValueError('Development sample changed')
    dialogue_eval = convert([row for row in dialogue_eval if not any(name in row['text'] for name in TRAIN_NAMES)])
    dialogue_train = convert(convert_training(training, {row['text'] for row in dialogue_eval}))
    clue_source = parquet.read_table(CLUE).to_pylist()
    duie = prepare_duie(parquet.read_table(DUIE).to_pylist())
    news_train = select_train(parquet.read_table(TRAIN).to_pylist(), clue_source)
    duie_texts = {row['text'] for row in duie}
    duie_subjects = {row['text'][row['left']:row['right']] for row in duie}
    news_train = [row for row in news_train if row['text'] not in duie_texts
                  and row['text'][:row['entity_length']] not in duie_subjects]
    clue_eval = select_clue(clue_source)
    for row in news_train + clue_eval:
        row.update(left=0, right=row['entity_length'], label=int(row['label'] == 'name'))
    news_train += [{'text': text, 'label': None} for text in NONE]
    pairs = paired_rows(TRAIN_NAMES, TRAIN_TEMPLATES, diverse=True)
    held = paired_rows(HELD_NAMES, HELD_TEMPLATES, diverse=True, held_variants=True)
    check_disjoint(news_train + dialogue_train + pairs, dialogue_eval + clue_eval + duie + held)
    groups = {'news_train': news_train, 'dialogue_train': dialogue_train, 'pairs': pairs,
              'dialogue_eval': dialogue_eval, 'held': held, 'clue': clue_eval, 'duie': duie}
    runtime.CHECKPOINT = SOURCE
    with tempfile.TemporaryDirectory(prefix='spora-natural-replay-') as directory:
        runtime.WORKING_CHECKPOINT = Path(directory) / 'not-created.pt'
        chat = runtime.load_chat(natural_write_heads_path=HEADS)
        data = {}
        for name, rows in groups.items():
            data[name] = extract(chat, rows)
            print(json.dumps({'part': name, 'rows': len(rows)}), flush=True)
        if runtime.WORKING_CHECKPOINT.exists():
            raise ValueError('Unexpected individual file')
    matrices = {name: pack(data[name]) for name in ('news_train', 'dialogue_train', 'pairs')}
    width = matrices['news_train'][0].shape[-1]
    parent = SpanSelector(width).eval()
    parent.load_state_dict(saved['state'], strict=True)
    candidate = SpanSelector(width)
    candidate.load_state_dict(saved['state'], strict=True)
    optimizer = torch.optim.AdamW(candidate.parameters(), lr=.00003, weight_decay=.01)
    for _ in range(150):
        losses = []
        for x, mask, target, usable in matrices.values():
            if not bool(usable.any()):
                raise ValueError('Empty training group')
            losses.append(F.cross_entropy(candidate(x[usable], mask[usable]), target[usable]))
        loss = sum(losses) / len(losses)
        if not torch.isfinite(loss):
            raise ValueError('Non-finite loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    candidate.eval()
    results = {'dialogue': {name: summarize_dialogue(head, data['dialogue_eval'])
                            for name, head in (('parent', parent), ('candidate', candidate))}}
    for group in ('held', 'clue', 'duie'):
        results[group] = {}
        for name, head in (('parent', parent), ('candidate', candidate)):
            rows = score(head, data[group])
            results[group][name] = {'cases': len(rows), 'exact': sum(row['exact'] for row in rows),
                                    'representable': sum(row['representable'] for row in rows)}
    if any(runtime.sha(path) != hashes[name] for name, path in paths.items()):
        raise ValueError('Protected source changed')
    OUT.mkdir()
    torch.save({'state': candidate.state_dict(), 'parent_sha256': hashes['parent'],
                'source_sha256': hashes}, OUT / 'head.pt')
    result = {'results': results, 'counts': {name: len(rows) for name, rows in groups.items()},
              'usable': {name: int(value[3].sum()) for name, value in matrices.items()},
              'source_sha256': hashes, 'head_sha256': runtime.sha(OUT / 'head.pt'),
              'seconds': time.perf_counter() - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Prior development samples and synthetic templates have been examined.',
                              'DuConv names are weak labels, not ground-truth subjects; multiple-name abstention is a heuristic.',
                              'Text and exact names excluded where specified; aliases and pretraining overlap remain possible.',
                              'No conversation context, identity binding, actual writes, history or real-world safety evaluated.',
                              'DuIE used for local evaluation only; data rights not independently verified.']}
    (OUT / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                     encoding='utf-8')
    print(json.dumps({'counts': result['counts'], 'usable': result['usable'],
                      'results': {group: {name: value.get('summary', value) for name, value in heads.items()}
                                  for group, heads in results.items()}}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
