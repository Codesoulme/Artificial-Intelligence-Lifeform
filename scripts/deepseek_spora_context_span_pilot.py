"""Train a contextual span head on isolated, authored attribution examples."""
import json
import argparse
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch
from torch.nn import functional as F
from scripts import deepseek_spora_runtime_chat as runtime
from scripts.deepseek_spora_general_subject_locator import extract, pack
from scripts.deepseek_spora_interleaved_natural_transaction import HEADS, SOURCE, source_paths
from scripts.deepseek_spora_joint_span_probe import SpanSelector
from scripts.deepseek_spora_near_name_replay import (TRAIN_NAMES, TRAIN_TEMPLATES, HELD_NAMES,
                                                    HELD_TEMPLATES, paired_rows, score)
from scripts.deepseek_spora_relation_subject_replay import (OUT as PARENT, REL_TRAIN, REL_HELD,
                                                          TRAIN_PATTERNS, HELD_PATTERNS, relation_rows)
from spora.research_context_span import ContextSpanSelector

OUT = ROOT / 'runs/deepseek-spora-context-span-pilot-20261117'
TRAIN_NAMES_2 = ('小秋', '阿禾', '小竹', '阿榆', '小青', '阿松', '小雪', '阿莉')
HELD_NAMES_2 = ('小庄', '阿齐', '小芮', '阿谭')
TRAIN_PREFIXES = ('{a}和{b}是同事，', '{a}与{b}住在同一座城市，')
HELD_PREFIXES = ('{a}和{b}是朋友，', '{a}与{b}一起旅行，')
TRAIN_SUFFIXES = (('前者喜欢喝茶。', 'a'), ('后者喜欢喝茶。', 'b'))
HELD_SUFFIXES = (('前者偏爱的饮料是咖啡。', 'a'), ('后者偏爱的饮料是咖啡。', 'b'))


def ambiguous_rows(names, *, held=False):
    patterns = (('有两位{name}，其中一位喜欢茶。', '两人都叫{name}，其中一人偏爱咖啡。')
                if not held else ('两个人都叫{name}，其中一人喜欢果汁。', '有两名{name}，一位偏爱豆浆。'))
    return [{'text': pattern.format(name=name), 'label': None}
            for name in names for pattern in patterns]


def abstention_count(head, items):
    x, mask, _, _ = pack(items)
    with torch.inference_mode():
        choices = head(x, mask).argmax(-1)
    return {'cases': len(items), 'abstained': int((choices == 0).sum())}


def contrast_rows(names, prefixes, suffixes):
    rows = []
    for i, a in enumerate(names):
        b = names[(i + 1) % len(names)]
        for prefix in prefixes:
            for suffix, target in suffixes:
                text = prefix.format(a=a, b=b) + suffix
                name = a if target == 'a' else b
                left = text.index(name)
                rows.append({'text': text, 'label': 1, 'left': left, 'right': left + len(name)})
    return rows


def main(*, matched=False):
    output = ROOT / 'runs/deepseek-spora-context-span-matched-20261117' if matched else OUT
    if output.exists():
        raise FileExistsError(output)
    started = time.perf_counter()
    torch.manual_seed(22491)
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {**source_paths(), 'head': PARENT / 'head.pt', 'head_report': PARENT / 'result.json'}
    hashes = {key: runtime.sha(path) for key, path in paths.items()}
    saved = torch.load(paths['head'], map_location='cpu', weights_only=True)
    report = json.loads(paths['head_report'].read_text(encoding='utf-8'))
    if (hashes['base'] != runtime.WEIGHT_SHA or hashes['head'] != report['head_sha256']
            or any(saved['source_sha256'][key] != hashes[key] for key in source_paths())):
        raise ValueError('Source provenance mismatch')
    groups = {
        'contrast_train': contrast_rows(TRAIN_NAMES_2, TRAIN_PREFIXES, TRAIN_SUFFIXES),
        'contrast_held': contrast_rows(HELD_NAMES_2, HELD_PREFIXES, HELD_SUFFIXES),
        'relation_train': relation_rows(REL_TRAIN, TRAIN_PATTERNS),
        'relation_held': relation_rows(REL_HELD, HELD_PATTERNS),
        'pairs_train': paired_rows(TRAIN_NAMES, TRAIN_TEMPLATES, diverse=True),
        'pairs_held': paired_rows(HELD_NAMES, HELD_TEMPLATES, diverse=True, held_variants=True),
    }
    if matched:
        groups['ambiguous_train'] = ambiguous_rows(TRAIN_NAMES_2)
        groups['ambiguous_held'] = ambiguous_rows(HELD_NAMES_2, held=True)
    train_names = ('contrast_train', 'relation_train', 'pairs_train') + (('ambiguous_train',) if matched else ())
    held_names = ('contrast_held', 'relation_held', 'pairs_held') + (('ambiguous_held',) if matched else ())
    train = [row['text'] for name in train_names for row in groups[name]]
    held = [row['text'] for name in held_names for row in groups[name]]
    if len(set(train)) != len(train) or set(train) & set(held):
        raise ValueError('Duplicate or overlapping texts')
    runtime.CHECKPOINT = SOURCE
    with tempfile.TemporaryDirectory(prefix='spora-context-span-') as directory:
        runtime.WORKING_CHECKPOINT = Path(directory) / 'not-created.pt'
        chat = runtime.load_chat(natural_write_heads_path=HEADS)
        data = {name: extract(chat, rows) for name, rows in groups.items()}
        if runtime.WORKING_CHECKPOINT.exists():
            raise ValueError('Unexpected individual file')
    batches = {name: pack(data[name]) for name in train_names}
    width = batches['pairs_train'][0].shape[-1]
    baseline = SpanSelector(width).eval()
    baseline.load_state_dict(saved['state'], strict=True)
    candidate = ContextSpanSelector(width, rank=32)
    candidate.start.load_state_dict(baseline.start.state_dict())
    candidate.end.load_state_dict(baseline.end.state_dict())
    candidate.abstain.load_state_dict(baseline.abstain.state_dict())
    if matched:
        torch.nn.init.zeros_(candidate.start_query.weight)
        torch.nn.init.zeros_(candidate.end_query.weight)
        x, mask, _, _ = batches['contrast_train']
        if not torch.allclose(baseline(x, mask), candidate(x, mask), rtol=0, atol=0):
            raise ValueError('Initial scores differ')
        baseline.train()
    trained = (('matched_linear', baseline), ('context', candidate)) if matched else (('context', candidate),)
    for _, head in trained:
        optimizer = torch.optim.AdamW(head.parameters(), lr=.00002, weight_decay=.01)
        for _ in range(150):
            losses = []
            for x, mask, target, usable in batches.values():
                if not bool(usable.any()):
                    raise ValueError('Empty training group')
                losses.append(F.cross_entropy(head(x[usable], mask[usable]), target[usable]))
            loss = sum(losses) / len(losses)
            if not bool(torch.isfinite(loss)):
                raise ValueError('Non-finite loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        head.eval()
    results = {}
    for group in ('contrast_held', 'relation_held', 'pairs_held'):
        results[group] = {}
        for name, head in ((('matched_linear', baseline), ('context', candidate)) if matched
                           else (('baseline', baseline), ('context', candidate))):
            rows = score(head, data[group])
            results[group][name] = {'cases': len(rows), 'exact': sum(row['exact'] for row in rows),
                                    'abstained': sum(row['selected'] is None for row in rows),
                                    'representable': sum(row['representable'] for row in rows)}
    if matched:
        results['ambiguous_held'] = {name: abstention_count(head, data['ambiguous_held'])
                                     for name, head in trained}
    if any(runtime.sha(path) != hashes[key] for key, path in paths.items()):
        raise ValueError('Protected source changed')
    output.mkdir()
    torch.save({'state': candidate.state_dict(), 'rank': candidate.rank,
                'source_sha256': hashes}, output / 'head.pt')
    if matched:
        torch.save({'state': baseline.state_dict(), 'source_sha256': hashes}, output / 'linear-head.pt')
    result = {'results': results, 'counts': {name: len(rows) for name, rows in groups.items()},
              'usable': {name: int(batch[3].sum()) for name, batch in batches.items()},
              'source_sha256': hashes, 'head_sha256': runtime.sha(output / 'head.pt'),
              'seconds': time.perf_counter() - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Artificial prefix pairs and four held people; matched mode trains both heads on the same examples.',
                              'Ambiguous examples are limited to synthetic homonyms; no natural no-subject examples.',
                              'Same-name multiple mentions evaluated as text equality, not exact mention position.',
                              'No independent natural data, identity routing, actual writes, or ordinary chat evaluation.',
                              'No individual file created; candidate remains research-only.']}
    (output / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                     encoding='utf-8')
    print(json.dumps({'results': results, 'usable': result['usable']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matched', action='store_true')
    main(matched=parser.parse_args().matched)
