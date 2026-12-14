"""Compare semantic evidence from frozen DeepSeek with the old packet-distance gate."""

import argparse
import json
import math
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_atomic_write as baseline
from scripts import run_spora_revision_pairs as suite
from scripts.run_spora_revision_pairs import file_sha256, read, save, journal_path


DATA = ROOT / 'data/spora-revision-admission-v1.json'
PINS = {DATA: '3aca790ef371f9e7a03473a1854fc0bcf9442adb4a6e99acbb850b7d996e85d3',
        Path(baseline.__file__): 'fa805742af71b8aa9ff0a00bea42bf099710371f479ecd39c91e4e36f3e4bfe0'}
FIELDS = {'residence': '住址', 'occupation': '职业'}


def bindings():
    if any(file_sha256(p) != h for p, h in PINS.items()):
        raise ValueError('Admission inputs changed')
    return baseline.inputs() | {str(p): file_sha256(p) for p in (DATA, Path(__file__))}


def cases():
    old = read(baseline.DATA)
    previous = [(field, a, b, label) for group, label in [('heldout', 'change'), ('aliases', 'alias')]
                for field, a, b in old[group]]
    fresh = read(DATA)['cases']
    if {v for _, a, b, _ in previous for v in (a, b)} & {v for _, a, b, _ in fresh for v in (a, b)}:
        raise ValueError('Reused development values')
    for split, group in [('development', previous), ('transfer', fresh)]:
        if len(group) != 24 or sum(label == 'change' for *_, label in group) != 16:
            raise ValueError('Unexpected split')
        for field, a, b, label in group:
            yield split, field, a, b, label


def prompts(field, before, after):
    for a, b in ((before, after), (after, before)):
        same, change = '相同，只是写法不同', '不同，实际内容有变化'
        for first, second, different in ((same, change, 'B'), (change, same, 'A')):
            yield (f'核对同一个人的两条{FIELDS[field]}记录。第一条：「{a}」。第二条：「{b}」。'
                   f'两个值的实际含义相同吗？A：{first}。B：{second}。'
                   '选择 A 或 B。'), different


def verdict(margins):
    if len(margins) != 4 or not all(type(v) in (int, float) and math.isfinite(v) for v in margins):
        raise ValueError('Four finite label margins required')
    # Average both option assignments within each ordering; disagreement is not evidence for a change.
    forward, reverse = sum(margins[:2]), sum(margins[2:])
    if min(forward, reverse) > 0:
        return 'change'
    return 'alias' if max(forward, reverse) < 0 else 'uncertain'


def evidence(chat, field, before, after):
    import torch
    from scripts.deepseek_addressed_read import closed_think_inputs

    tok = chat.tokenizer
    ids = [tok.encode(k, add_special_tokens=False) for k in ('A', 'B')]
    if any(len(idx) != 1 for idx in ids) or ids[0] == ids[1]:
        raise ValueError('Expected distinct single-token choices')
    margins = []
    with torch.inference_mode():
        for prompt, different in prompts(field, before, after):
            inputs = closed_think_inputs(tok, prompt, chat.base.device)
            hidden = chat.base.model(**inputs, use_cache=False).last_hidden_state[0, -1]
            logits = chat.base.lm_head(hidden).float()
            gap = float(logits[ids[0][0]] - logits[ids[1][0]])
            margins.append(gap if different == 'A' else -gap)
    return margins


def summarize(rows):
    result = {}
    gates = read(DATA)['gates']
    for split in ('development', 'transfer'):
        group = [r for r in rows if r['split'] == split]
        result[split] = {}
        for arm in ('distance', 'semantic'):
            writes = [r for r in group if r[arm] == 'change']
            correct = sum(r['label'] == 'change' for r in writes)
            errors = len(writes) - correct
            result[split][arm] = {'changes': correct, 'alias_writes': errors,
                'uncertain': sum(r[arm] == 'uncertain' for r in group),
                'signal_pass': correct == gates['changes'] and errors <= gates['alias_writes']}
    return result


def run(output):
    import torch

    inputs = bindings()
    output.mkdir(exist_ok=False)
    profile = output / 'isolated.pt'
    shutil.copyfile(suite.PARENT_PROFILE, profile)
    shutil.copyfile(suite.PARENT_JOURNAL, journal_path(profile))
    chat = suite.load_chat(profile)
    torch.cuda.reset_peak_memory_stats()
    rows = []
    with (output / 'signals.jsonl').open('x', encoding='utf-8') as stream:
        for split, field, before, after, label in cases():
            old = baseline.probe(chat, field, before, after, controls=False)
            start = time.perf_counter()
            margins = evidence(chat, field, before, after)
            row = dict(split=split, field=field, before=before, after=after, label=label,
                       distance='change' if old['write'] else 'deferred', strength=old['strength'],
                       margins=margins, semantic=verdict(margins), ms=1000 * (time.perf_counter() - start))
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            stream.flush()
            rows.append(row)
            if len(rows) % 8 == 0:
                print(len(rows), 'pairs scored', flush=True)
    if (inputs != bindings() or file_sha256(profile) != suite.FROZEN[suite.PARENT_PROFILE]
            or file_sha256(journal_path(profile)) != suite.FROZEN[suite.PARENT_JOURNAL]
            or chat.state.structured_text.revision != 3):
        raise ValueError('Unexpected mutation')
    summary = summarize(rows)
    save(output / 'result.json', {'inputs': inputs, 'summary': summary, 'synthetic': True, 'publishable': False,
         'p95_ms': suite.p95([r['ms'] for r in rows]), 'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
         'signals_sha256': file_sha256(output / 'signals.jsonl')})
    print(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    run(parser.parse_args().output.resolve())
