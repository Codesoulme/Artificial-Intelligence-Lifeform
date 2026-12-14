"""Frozen-feature paired-name span replay; isolated developmental experiment."""
import json
import argparse
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import pyarrow.parquet as parquet
import torch
from torch.nn import functional as F

from scripts import deepseek_spora_runtime_chat as runtime
from scripts.audit_duie_subject_relations import SOURCE as DUIE, SOURCE_SHA as DUIE_SHA
from scripts.deepseek_cluener_locator_train import TRAIN, TRAIN_SHA
from scripts.deepseek_cluener_span_audit import SOURCE as CLUE, SOURCE_SHA as CLUE_SHA
from scripts.deepseek_spora_general_subject_locator import OUT as PARENT, extract, pack
from scripts.deepseek_spora_interleaved_natural_transaction import HEADS, SOURCE, source_paths
from scripts.deepseek_spora_joint_dialogue_replay import NONE
from scripts.deepseek_spora_joint_span_probe import SpanSelector
from scripts.deepseek_spora_natural_write_span_diagnostic import selected_text
from scripts.deepseek_spora_subject_span_type_probe import prepare_duie
from scripts.deepseek_spora_subject_type_cluener_audit import select as select_clue
from scripts.deepseek_spora_subject_type_news_replay import select_train

OUT = ROOT / 'runs/deepseek-spora-near-name-replay-20261116'
TRAIN_NAMES = ('小竹', '阿榆', '小秋', '阿禾', '小青', '阿松', '小雪', '阿莉')
HELD_NAMES = ('小舟', '阿澄', '小岚', '阿珂')
TRAIN_TEMPLATES = ('{name}偏爱的饮料是茶。', '我知道{name}喜欢咖啡。')
HELD_TEMPLATES = ('{name}最近喜欢喝果汁。', '听说{name}最喜欢豆浆。')


def paired_rows(names, templates, *, diverse=False, held_variants=False):
    rows = []
    for name in names:
        subjects = (name, name + name[-1])
        if diverse:
            suffixes = ('晴', '宁') if held_variants else ('月', '川')
            subjects += (name + suffixes[0], name + suffixes[1],
                         ('林' if held_variants else '阿') + name,
                         name[0] + ('雨' if held_variants else '新') + name[1:])
        for subject in subjects:
            for template in templates:
                text = template.format(name=subject)
                left = text.index(subject)
                rows.append({'text': text, 'label': 1, 'left': left, 'right': left + len(subject),
                             'pair_kind': 'base' if subject == name else 'extended'})
    if len({row['text'] for row in rows}) != len(rows):
        raise ValueError('Duplicate paired example')
    return rows


def score(head, items):
    x, mask, _, _ = pack(items)
    with torch.inference_mode():
        logits = head(x, mask)
    width = x.shape[1]
    rows = []
    for index, item in enumerate(items):
        choice = int(logits[index].argmax())
        selected = torch.zeros(len(item['mask']), dtype=torch.bool)
        if choice:
            left, right = divmod(choice - 1, width)
            if right >= len(selected):
                raise ValueError('Selected padding')
            selected[left:right + 1] = True
        actual = selected_text(item['row']['text'], selected, item['offsets'], item['start']) if choice else None
        expected = item['row']['text'][item['row']['left']:item['row']['right']]
        rows.append({'exact': actual == expected, 'selected': actual,
                     'expected': expected, 'representable': item['representable'],
                     'pair_kind': item['row'].get('pair_kind')})
    return rows


def main(*, diverse=False):
    output = ROOT / 'runs/deepseek-spora-near-name-diverse-20261116' if diverse else OUT
    parent_dir = OUT if diverse else PARENT
    if output.exists():
        raise FileExistsError(output)
    started = time.perf_counter()
    torch.manual_seed(81213)
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {**source_paths(), 'train_data': TRAIN, 'clue': CLUE, 'duie': DUIE,
             'parent': parent_dir / 'head.pt', 'parent_report': parent_dir / 'result.json'}
    hashes = {name: runtime.sha(path) for name, path in paths.items()}
    report = json.loads(paths['parent_report'].read_text(encoding='utf-8'))
    saved = torch.load(paths['parent'], map_location='cpu', weights_only=True)
    if (hashes['base'] != runtime.WEIGHT_SHA or hashes['train_data'] != TRAIN_SHA
            or hashes['clue'] != CLUE_SHA or hashes['duie'] != DUIE_SHA
            or hashes['parent'] != report['head_sha256']
            or any(saved['source_sha256'][name] != hashes[name] for name in source_paths())):
        raise ValueError('Source provenance mismatch')
    if set(TRAIN_NAMES) & set(HELD_NAMES):
        raise ValueError('Held names overlap')
    clue_source = parquet.read_table(CLUE).to_pylist()
    duie = prepare_duie(parquet.read_table(DUIE).to_pylist())
    news = select_train(parquet.read_table(TRAIN).to_pylist(), clue_source)
    excluded_texts = {row['text'] for row in duie}
    excluded_subjects = {row['text'][row['left']:row['right']] for row in duie}
    news = [row for row in news if row['text'] not in excluded_texts
            and row['text'][:row['entity_length']] not in excluded_subjects]
    clue_eval = select_clue(clue_source)
    for row in news + clue_eval:
        row.update(left=0, right=row['entity_length'], label=int(row['label'] == 'name'))
    paired = paired_rows(TRAIN_NAMES, TRAIN_TEMPLATES, diverse=diverse)
    held = paired_rows(HELD_NAMES, HELD_TEMPLATES, diverse=diverse, held_variants=diverse)
    stress = [{'text': text, 'label': 1, 'left': 0, 'right': len(name), 'pair_kind': 'stress'}
              for name, text in (('小林', '小林偏爱的饮料是酸奶。'),
                                 ('小林林', '小林林偏爱的饮料是咖啡。'),
                                 *([('小林月', '小林月偏爱的饮料是咖啡。'),
                                    ('小林川', '小林川偏爱的饮料是果汁。')] if diverse else []))]
    groups = {'replay': news + [{'text': text, 'label': None} for text in NONE],
              'pairs': paired, 'held': held, 'stress': stress, 'clue': clue_eval, 'duie': duie}
    runtime.CHECKPOINT = SOURCE
    with tempfile.TemporaryDirectory(prefix='spora-near-name-') as directory:
        runtime.WORKING_CHECKPOINT = Path(directory) / 'not-created.pt'
        chat = runtime.load_chat(natural_write_heads_path=HEADS)
        data = {}
        for name, rows in groups.items():
            data[name] = extract(chat, rows)
            print(json.dumps({'part': name, 'rows': len(rows)}), flush=True)
        if runtime.WORKING_CHECKPOINT.exists():
            raise ValueError('Unexpected individual file')
    rx, rm, ry, rok = pack(data['replay'])
    px, pm, py, pok = pack(data['pairs'])
    if not bool(pok.all()):
        print(json.dumps({'paired_not_representable': int((~pok).sum())}), flush=True)
    parent = SpanSelector(rx.shape[-1]).eval()
    parent.load_state_dict(saved['state'], strict=True)
    candidate = SpanSelector(rx.shape[-1])
    candidate.load_state_dict(saved['state'], strict=True)
    optimizer = torch.optim.AdamW(candidate.parameters(), lr=.00003, weight_decay=.01)
    for _ in range(150):
        loss = (F.cross_entropy(candidate(rx[rok], rm[rok]), ry[rok])
                + F.cross_entropy(candidate(px[pok], pm[pok]), py[pok])) / 2
        if not torch.isfinite(loss):
            raise ValueError('Non-finite loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    candidate.eval()
    results = {}
    for group in ('held', 'stress', 'clue', 'duie'):
        results[group] = {}
        for name, head in (('parent', parent), ('candidate', candidate)):
            rows = score(head, data[group])
            if group in ('clue', 'duie'):
                for row in rows:
                    row.pop('selected')
                    row.pop('expected')
            results[group][name] = {'cases': len(rows), 'exact': sum(row['exact'] for row in rows),
                                    'representable': sum(row['representable'] for row in rows), 'rows': rows}
    if any(runtime.sha(path) != hashes[name] for name, path in paths.items()):
        raise ValueError('Protected input changed')
    output.mkdir()
    torch.save({'state': candidate.state_dict(), 'parent_sha256': hashes['parent'],
                'source_sha256': hashes}, output / 'head.pt')
    result = {'results': results, 'train_pairs': len(paired), 'train_pairs_usable': int(pok.sum()),
              'source_sha256': hashes, 'head_sha256': runtime.sha(output / 'head.pt'),
              'seconds': time.perf_counter() - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Small synthetic name pairs; training and held templates differ but share construction.',
                              'Stress names and evaluation sets were previously examined, not sealed tests.',
                              'Exact name-set split does not establish alias or substring independence.',
                              'No actual routing, history, memory write, crash recovery, or independent human evaluation.',
                              'DuIE license unspecified; used for local inference only.']}
    (output / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                     encoding='utf-8')
    print(json.dumps({group: {name: {'cases': r['cases'], 'exact': r['exact']}
                              for name, r in heads.items()} for group, heads in results.items()}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diverse', action='store_true')
    main(diverse=parser.parse_args().diverse)
