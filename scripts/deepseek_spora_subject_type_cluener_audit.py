"""Read-only cross-domain audit of a synthetic subject-type probe."""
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
from scripts.deepseek_cluener_span_audit import SOURCE, SOURCE_SHA
from scripts.deepseek_spora_interleaved_natural_transaction import HEADS, SOURCE as CHECKPOINT, source_paths
from scripts.deepseek_spora_subject_type_probe import OUT as PROBE, features

OUT = ROOT / 'runs/deepseek-spora-subject-type-cluener-audit-20261116.json'
COUNTS = {'name': 30, 'company': 15, 'organization': 15}


def select(source, counts=COUNTS):
    groups = {label: [] for label in counts}
    seen = set()
    for index, row in enumerate(source):
        text, entities = row.get('text'), row.get('entities')
        if not isinstance(text, str) or not 8 <= len(text) <= 80 or not isinstance(entities, list):
            continue
        digest = hashlib.sha256(text.encode('utf-8')).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        leading = [entity for entity in entities if entity.get('start_offset') == 0]
        if len(leading) != 1:
            continue
        entity = leading[0]
        label, end, surface = entity.get('label'), entity.get('end_offset'), entity.get('entity')
        if label not in groups:
            continue
        if type(end) is not int or not 0 < end <= len(text) or text[:end] != surface:
            raise ValueError('Invalid leading entity annotation')
        groups[label].append({'text': text, 'label': label, 'source_index': index,
                              'text_sha256': digest, 'entity_length': end})
    selected = []
    for label, count in counts.items():
        candidates = sorted(groups[label], key=lambda row: row['text_sha256'])
        if len(candidates) < count:
            raise ValueError(f'Insufficient {label} examples')
        selected.extend(candidates[:count])
    return selected


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {**source_paths(), 'dataset': SOURCE, 'probe': PROBE / 'head.pt',
             'probe_report': PROBE / 'result.json'}
    hashes = {name: runtime.sha(path) for name, path in paths.items()}
    report = json.loads(paths['probe_report'].read_text(encoding='utf-8'))
    saved = torch.load(paths['probe'], map_location='cpu', weights_only=True)
    if (hashes['base'] != runtime.WEIGHT_SHA or hashes['dataset'] != SOURCE_SHA
            or hashes['probe'] != report['head_sha256']
            or any(saved['source_sha256'][name] != hashes[name] for name in source_paths())):
        raise ValueError('Source provenance mismatch')
    rows = select(parquet.read_table(SOURCE).to_pylist())
    runtime.CHECKPOINT = CHECKPOINT
    with tempfile.TemporaryDirectory(prefix='spora-subject-cluener-') as directory:
        runtime.WORKING_CHECKPOINT = Path(directory) / 'not-created.pt'
        chat = runtime.load_chat(natural_write_heads_path=HEADS)
        vectors = features(chat, rows)
        if runtime.WORKING_CHECKPOINT.exists():
            raise ValueError('Unexpected working individual')
    head = nn.Linear(saved['state']['weight'].shape[1], 1).eval()
    head.load_state_dict(saved['state'], strict=True)
    with torch.inference_mode():
        scores = head(vectors).sigmoid().flatten().tolist()
    output = []
    for row, score in zip(rows, scores):
        expected_person = row['label'] == 'name'
        output.append({'source_index': row['source_index'], 'text_sha256': row['text_sha256'],
                       'label': row['label'], 'entity_length': row['entity_length'],
                       'person_probability': score, 'predicted_person': score >= .5,
                       'matches_entity_type': (score >= .5) == expected_person})
    summary = {}
    for label in COUNTS:
        subset = [row for row in output if row['label'] == label]
        summary[label] = {'cases': len(subset), 'matched': sum(row['matches_entity_type'] for row in subset),
                          'predicted_person': sum(row['predicted_person'] for row in subset)}
    if any(runtime.sha(path) != hashes[name] for name, path in paths.items()):
        raise ValueError('Protected source changed')
    result = {'summary': summary, 'rows': output, 'source_sha256': hashes,
              'seconds': time.perf_counter() - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Natural news text, not conversational memory observations.',
                              'Beginning with a labeled entity does not prove it is the grammatical subject.',
                              'Annotations may be incomplete or wrong; duplicate or related sources may occur.',
                              'This validation split was previously used in this project; pretraining overlap unknown.',
                              'No actual memory routing, write, identity, or truth assessment.',
                              'No source text is exported; underlying source rights not independently verified.']}
    with OUT.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
