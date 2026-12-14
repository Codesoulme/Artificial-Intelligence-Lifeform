"""Read frozen representations before A/B verbalization; fit only on old development pairs."""

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_admission_signal as signal
from scripts.run_spora_revision_pairs import file_sha256, read, save, journal_path
from spora.candidate_semantic import prototype_direction
from spora.language_training import atomic_save
import torch
from torch.nn import functional as F


DATA = ROOT / 'data/spora-revision-admission-v2.json'
OLD = ROOT / 'runs/research/spora-admission-signal-v1-20261214'
PINS = {DATA: '0bac459ff2e225cdcf9179bb5468b83ec924890b985212d1ee9b7c661fccf1f7',
        Path(signal.__file__): 'a52745ddee957061fbdcf1daf6cbb2604462c875a58f7294ff2fca149e237734',
        OLD / 'result.json': 'fa5e94ef303bc02d245c5158aa324398af54d08685c949a364fedf442ef3e038'}


def inputs():
    previous = read(OLD / 'result.json')
    if (any(file_sha256(p) != h for p, h in PINS.items()) or signal.bindings() != previous['inputs']
            or file_sha256(OLD / 'signals.jsonl') != previous['signals_sha256']):
        raise ValueError('Frozen experiment drift')
    return {str(p): file_sha256(p) for p in (*PINS, Path(__file__), ROOT / 'spora/candidate_semantic.py')}


def partitions():
    old = list(signal.cases())
    train = [(f, a, b, label) for split, f, a, b, label in old if split == 'development']
    test = read(DATA)['cases']
    prior = {v for _, _, a, b, _ in old for v in (a, b)}
    fresh = {v for _, a, b, _ in test for v in (a, b)}
    if len(train) != 24 or len(fresh) != 48 or fresh & prior:
        raise ValueError('Invalid partition')
    for field in signal.FIELDS:
        for split in (train, test):
            if [sum(f == field and l == label for f, _, _, l in split) for label in ('change', 'alias')] != [8, 4]:
                raise ValueError('Unexpected class proportions')
    return train, test


@torch.inference_mode()
def feature(chat, field, before, after):
    from scripts.deepseek_addressed_read import closed_think_inputs

    views = []
    for prompt, _ in signal.prompts(field, before, after):
        inputs = closed_think_inputs(chat.tokenizer, prompt, chat.base.device)
        hidden = chat.base.model(**inputs, use_cache=False).last_hidden_state[0, -1]
        views.append(F.normalize(hidden.float().cpu(), dim=0))
    return F.normalize(torch.stack(views).mean(0), dim=0)


def fit(rows):
    # Equal class weight, with the decision boundary halfway between the two means.
    change, alias = (torch.stack([x for label, x in rows if label == target]) for target in ('change', 'alias'))
    if len(change) != 2 * len(alias):
        raise ValueError('Expected 2:1 training groups')
    direction = prototype_direction(change, alias.repeat(2, 1))
    if not torch.isfinite(direction).all() or direction.norm() < .99:
        raise ValueError('Invalid prototype direction')
    return {'direction': direction, 'midpoint': (change.mean(0) + alias.mean(0)) / 2}


def margin(head, x):
    score = float((x - head['midpoint']) @ head['direction'])
    if not torch.isfinite(torch.tensor(score)):
        raise ValueError('Invalid projection')
    return score


def run(output):
    from scripts import run_spora_revision_pairs as suite
    import shutil

    hashes = inputs()
    train, test = partitions()
    output.mkdir(exist_ok=False)
    profile = output / 'isolated.pt'
    shutil.copyfile(suite.PARENT_PROFILE, profile)
    shutil.copyfile(suite.PARENT_JOURNAL, journal_path(profile))
    chat = suite.load_chat(profile)
    torch.cuda.reset_peak_memory_stats()
    heads = {}
    for field in signal.FIELDS:
        rows = [(label, feature(chat, f, a, b)) for f, a, b, label in train if f == field]
        heads[field] = fit(rows)
        print(field, 'fit', len(rows), flush=True)
    head_path = output / 'prototype.pt'
    atomic_save(heads, head_path)
    digest = file_sha256(head_path)
    heads = torch.load(head_path, map_location='cpu', weights_only=True)
    results = []
    with (output / 'results.jsonl').open('x', encoding='utf-8') as stream:
        for field, a, b, label in test:
            old = signal.baseline.probe(chat, field, a, b, controls=False)
            start = time.perf_counter()
            score = margin(heads[field], feature(chat, field, a, b))
            row = dict(field=field, before=a, after=b, label=label, distance=old['write'], score=score,
                       prediction='change' if score > 0 else 'alias' if score < 0 else 'uncertain',
                       ms=(time.perf_counter() - start) * 1000)
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            stream.flush()
            results.append(row)
            if len(results) % 8 == 0:
                print('transfer', len(results), flush=True)
    if (inputs() != hashes or file_sha256(head_path) != digest or chat.state.structured_text.revision != 3
            or file_sha256(profile) != suite.FROZEN[suite.PARENT_PROFILE]
            or file_sha256(journal_path(profile)) != suite.FROZEN[suite.PARENT_JOURNAL]):
        raise ValueError('Changed inputs')
    summary = {}
    for arm in ('distance', 'prediction'):
        writes = [r for r in results if r[arm] == (True if arm == 'distance' else 'change')]
        summary[arm] = {label: sum(r['label'] == label for r in writes) for label in ('change', 'alias')}
    save(output / 'result.json', {'summary': summary, 'inputs': hashes, 'head': digest, 'publishable': False,
         'synthetic': True, 'results': file_sha256(output / 'results.jsonl'),
         'p95_ms': suite.p95([r['ms'] for r in results]), 'peak_gpu_bytes': torch.cuda.max_memory_allocated()})
    print(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    run(parser.parse_args().output.resolve())
