"""Read-only subject-type head comparison on annotated DuIE relation records."""
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import pyarrow.parquet as parquet
import torch
from torch import nn

from scripts import deepseek_spora_runtime_chat as runtime
from scripts.audit_duie_subject_relations import SOURCE as DATA, SOURCE_SHA, PERSON_TYPES, ORG_TYPES
from scripts.deepseek_spora_interleaved_natural_transaction import HEADS, SOURCE, source_paths
from scripts.deepseek_spora_subject_type_news_replay import OUT as NEWS
from scripts.deepseek_spora_subject_type_probe import OUT as PARENT, features

OUT = ROOT / 'runs/deepseek-spora-subject-type-duie-audit-20261116.json'


def select(rows, count=30):
    groups = {'person': [], 'organization': []}
    seen = set()
    for index, row in enumerate(rows):
        text, facts = row.get('text'), row.get('spo_list')
        if not isinstance(text, str) or not 8 <= len(text) <= 100 or not isinstance(facts, list) or not facts:
            continue
        digest = hashlib.sha256(text.encode('utf-8')).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        subjects, categories = set(), set()
        for fact in facts:
            subject, kind = fact.get('subject'), fact.get('subject_type')
            if not isinstance(subject, str) or not subject or not isinstance(kind, str):
                categories.add('invalid')
                continue
            subjects.add(subject)
            categories.add('person' if kind in PERSON_TYPES else 'organization' if kind in ORG_TYPES else 'other')
        if len(subjects) != 1 or len(categories) != 1:
            continue
        group = next(iter(categories))
        subject = next(iter(subjects))
        if group not in groups or text.count(subject) != 1:
            continue
        groups[group].append({'text': text, 'label': int(group == 'person'), 'group': group,
                              'source_index': index, 'text_sha256': digest,
                              'subject_sha256': hashlib.sha256(subject.encode('utf-8')).hexdigest()})
    result = []
    for group in ('person', 'organization'):
        candidates = sorted(groups[group], key=lambda row: row['text_sha256'])
        if len(candidates) < count:
            raise ValueError(f'Insufficient {group} cases')
        result.extend(candidates[:count])
    return result


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {**source_paths(), 'dataset': DATA, 'parent': PARENT / 'head.pt',
             'parent_report': PARENT / 'result.json', 'news': NEWS / 'head.pt',
             'news_report': NEWS / 'result.json'}
    hashes = {name: runtime.sha(path) for name, path in paths.items()}
    parent_report = json.loads(paths['parent_report'].read_text(encoding='utf-8'))
    news_report = json.loads(paths['news_report'].read_text(encoding='utf-8'))
    parent = torch.load(paths['parent'], map_location='cpu', weights_only=True)
    news = torch.load(paths['news'], map_location='cpu', weights_only=True)
    if (hashes['base'] != runtime.WEIGHT_SHA or hashes['dataset'] != SOURCE_SHA
            or hashes['parent'] != parent_report['head_sha256'] or hashes['news'] != news_report['head_sha256']
            or news['parent_sha256'] != hashes['parent']
            or any(parent['source_sha256'][name] != hashes[name] for name in source_paths())):
        raise ValueError('Source provenance mismatch')
    selected = select(parquet.read_table(DATA).to_pylist())
    runtime.CHECKPOINT = SOURCE
    with tempfile.TemporaryDirectory(prefix='spora-subject-duie-') as directory:
        runtime.WORKING_CHECKPOINT = Path(directory) / 'not-created.pt'
        chat = runtime.load_chat(natural_write_heads_path=HEADS)
        vectors = features(chat, selected)
        if runtime.WORKING_CHECKPOINT.exists():
            raise ValueError('Unexpected working individual')
    scores = {}
    with torch.inference_mode():
        for label, saved in (('parent', parent), ('news', news)):
            head = nn.Linear(saved['state']['weight'].shape[1], 1).eval()
            head.load_state_dict(saved['state'], strict=True)
            scores[label] = head(vectors).sigmoid().flatten().tolist()
    details = []
    for index, row in enumerate(selected):
        decisions = {label: {'probability': score[index], 'predicted_person': score[index] >= .5,
                             'correct': (score[index] >= .5) == bool(row['label'])}
                     for label, score in scores.items()}
        details.append({key: row[key] for key in ('group', 'source_index', 'text_sha256', 'subject_sha256')}
                       | {'decisions': decisions})
    summary = {}
    for group in ('person', 'organization'):
        subset = [row for row in details if row['group'] == group]
        summary[group] = {'cases': len(subset),
                          **{label: {'correct': sum(row['decisions'][label]['correct'] for row in subset),
                                     'predicted_person': sum(row['decisions'][label]['predicted_person'] for row in subset)}
                             for label in scores}}
    if any(runtime.sha(path) != hashes[name] for name, path in paths.items()):
        raise ValueError('Protected source changed')
    result = {'summary': summary, 'rows': details, 'source_sha256': hashes,
              'seconds': time.perf_counter() - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Relation subject annotations may be missing or incorrect; other entities may appear.',
                              'Unique annotated subject does not establish a unique person or a write instruction.',
                              'Encyclopedic texts, not natural conversation or memory corrections.',
                              'Subject may occur anywhere; whole-sentence type head was not conditioned on gold span.',
                              'Public dataset or overlapping text may have appeared in base pretraining.',
                              'Mirror license unspecified; no dataset text exported or model training performed.']}
    with OUT.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
