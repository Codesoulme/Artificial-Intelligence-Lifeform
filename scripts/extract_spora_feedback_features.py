"""Extract question-only features from an isolated, frozen DeepSeek profile; no label fitting."""

from collections import Counter
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_coordinates as parent
from scripts.audit_spora_coordinates import coordinate_signal, probe, suite
from scripts.run_spora_revision_pairs import file_sha256, read, save, journal_path
from spora.language_training import atomic_save
import torch


FEEDBACK = ROOT / 'data/spora-admission-feedback-v1.json'
TRANSFER = ROOT / 'data/spora-admission-transfer-v3.json'
PREVIOUS = ROOT / 'runs/research/spora-coordinate-v1-20261214'
PINS = {
    FEEDBACK: 'e1d1941dc317098cdd1c1a859e4f670f8d87020cfe15a5b8bc8f7f0d54fdba08',
    TRANSFER: '7535e0b689eb21101fa29fae0468863fb5d316fa071a46e1fa31a3a0331e05ae',
    Path(parent.__file__): 'd574544beda1ca0439bd195b4defabb4550d8294f5cb64a554a61bfb520287e4',
    PREVIOUS / 'result.json': '9d3653998bed559eeda2eeec226b782f6cccab2d5b5771554e9b2d9eb1a4a4af',
    PREVIOUS / 'replay.json': '82defcec9851f244925c4fbd6d400a65efd48fde232adffbf601099c18252b8d',
}


def inputs():
    if any(file_sha256(p) != h for p, h in PINS.items()):
        raise ValueError('Frozen feedback inputs changed')
    summary = read(PREVIOUS / 'result.json')
    if (parent.inputs() != summary['inputs'] or file_sha256(PREVIOUS / 'answers.jsonl') != summary['answers']
            or read(PREVIOUS / 'replay.json')['result_sha256'] != PINS[PREVIOUS / 'result.json']):
        raise ValueError('Previous run not bound to replay')
    return {str(p): file_sha256(p) for p in (*PINS, Path(__file__))}


def partitions():
    anchors, _ = probe.partitions()
    old = [(f, a, b, label) for _, f, a, b, label, _ in parent.matrix()]
    first, second = read(FEEDBACK)['rounds']
    transfer = read(TRANSFER)['cases']
    used = {v for _, _, a, b, _ in probe.signal.cases() for v in (a, b)}
    used.update(v for _, a, b, _ in old for v in (a, b))
    for group, size in ((first, 8), (second, 8), (transfer, 40)):
        values = {v for _, a, b, _ in group for v in (a, b)}
        counts = Counter((f, label) for f, _, _, label in group)
        if (len(values) != 2 * size or values & used or len(group) != size or
                any(counts[f, l] != size // 4 for f in probe.signal.FIELDS for l in ('alias', 'change'))):
            raise ValueError('Invalid or overlapping feedback groups')
        used.update(values)
    return {'anchor': anchors, 'feedback1': first, 'feedback2': second, 'regression': old, 'transfer': transfer}


def label(score):
    return 'change' if score > 0 else 'alias' if score < 0 else 'uncertain'


def run(output):
    hashes = inputs()
    groups = partitions()
    output.mkdir(exist_ok=False)
    profile = output / 'isolated.pt'
    shutil.copyfile(suite.PARENT_PROFILE, profile)
    shutil.copyfile(suite.PARENT_JOURNAL, journal_path(profile))
    chat = suite.load_chat(profile)
    previous = [json.loads(line) for line in (PREVIOUS / 'answers.jsonl').read_text('utf-8').splitlines()]
    heads = torch.load(parent.replay.SOURCE / 'prototype.pt', map_location='cpu', weights_only=True)
    torch.cuda.reset_peak_memory_stats()
    artifacts = {}
    for name, rows in groups.items():
        features = []
        for i, (field, a, b, _) in enumerate(rows):
            x = probe.feature(chat, field, a, b)
            if name == 'regression':
                old = previous[i]
                result = coordinate_signal(field, a, b) or label(probe.margin(heads[field], x))
                if (field, a, b, result) != tuple(old[k] for k in ('field', 'before', 'after', 'combined')):
                    raise ValueError('Parent predictions changed')
            features.append(x)
            if (i + 1) % 12 == 0 or i + 1 == len(rows):
                print(name, i + 1, 'of', len(rows), flush=True)
        path = output / (name + '.pt')
        atomic_save(torch.stack(features), path)
        artifacts[name] = file_sha256(path)
    if (hashes != inputs() or chat.state.structured_text.revision != 3
            or file_sha256(profile) != suite.FROZEN[suite.PARENT_PROFILE]
            or file_sha256(journal_path(profile)) != suite.FROZEN[suite.PARENT_JOURNAL]):
        raise ValueError('Isolation failure')
    save(output / 'manifest.json', {'inputs': hashes, 'features': artifacts, 'parent_reproduced': len(previous),
         'peak_gpu_bytes': torch.cuda.max_memory_allocated(), 'synthetic': True, 'publishable': False})


if __name__ == '__main__':
    run(Path(sys.argv[1]).resolve())
