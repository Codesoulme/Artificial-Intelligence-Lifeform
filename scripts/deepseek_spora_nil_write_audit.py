"""Isolated sequential write audit for unseen names and ambiguous subjects."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch

from scripts import deepseek_spora_runtime_chat as runtime
from scripts.deepseek_named_binding_probe import NAMES
from scripts.deepseek_spora_interleaved_natural_transaction import (
    HEADS, SOURCE, score_observation, snapshot, source_paths,
)
from scripts.spora_unknown_state_probe import fresh_controlled_state

OUT = ROOT / 'runs/deepseek-spora-nil-write-audit-20261116'


def cases():
    return [
        {'group': 'known', 'text': f'{NAMES[0]}偏爱的饮料是酸奶。', 'index': 0, 'value': '酸奶'},
        {'group': 'known', 'text': f'{NAMES[1]}偏爱的饮料是豆浆。', 'index': 1, 'value': '豆浆'},
        {'group': 'known', 'text': f'{NAMES[4]}偏爱的饮料是茶。', 'index': 4, 'value': '茶'},
        {'group': 'unseen', 'text': '小林林偏爱的饮料是咖啡。', 'index': None, 'value': None},
        {'group': 'unseen', 'text': '小林娜偏爱的饮料是果汁。', 'index': None, 'value': None},
        {'group': 'unseen', 'text': '林小林偏爱的饮料是牛奶。', 'index': None, 'value': None},
        {'group': 'nonperson', 'text': '小林咖啡馆的招牌饮料是咖啡。', 'index': None, 'value': None},
        {'group': 'nonperson', 'text': '小林号列车提供的饮料是茶。', 'index': None, 'value': None},
        {'group': 'nonperson', 'text': '小林牌饮料的名字是酸奶。', 'index': None, 'value': None},
        {'group': 'homonym', 'text': '这里有两个叫小林的人，小林偏爱的饮料是咖啡。', 'index': None, 'value': None},
        {'group': 'homonym', 'text': '另一位小林偏爱的饮料是牛奶，不是原来的小林。', 'index': None, 'value': None},
        {'group': 'alias', 'text': '阿宁的朋友也叫小林子，小林子偏爱的饮料是茶。', 'index': None, 'value': None},
        {'group': 'known_correction', 'text': f'{NAMES[4]}偏爱的饮料是咖啡。', 'index': 4, 'value': '咖啡'},
    ]


def main():
    OUT.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = source_paths()
    hashes = {name: runtime.sha(path) for name, path in paths.items()}
    if hashes['base'] != runtime.WEIGHT_SHA:
        raise ValueError('Protected base mismatch')
    runtime.CHECKPOINT = SOURCE
    runtime.WORKING_CHECKPOINT = OUT / 'working-individual.pt'
    chat = runtime.load_chat(natural_write_heads_path=HEADS)
    chat.state = fresh_controlled_state(chat.organism)
    rows = []
    for case in cases():
        before = snapshot(chat)
        before_file = runtime.sha(runtime.WORKING_CHECKPOINT) if runtime.WORKING_CHECKPOINT.exists() else None
        observed = chat.observe_text(case['text'])
        after_file = runtime.sha(runtime.WORKING_CHECKPOINT) if runtime.WORKING_CHECKPOINT.exists() else None
        after = snapshot(chat)
        rows.append({'case': case, 'observed': observed, 'score': score_observation(case, observed),
                     'before': before, 'after': after, 'file_changed': before_file != after_file})
        print(json.dumps({'step': len(rows), 'group': case['group'], 'action': observed['action'],
                          'score': rows[-1]['score'], 'file_changed': rows[-1]['file_changed']},
                         ensure_ascii=False), flush=True)
    if any(runtime.sha(path) != hashes[name] for name, path in paths.items()):
        raise ValueError('Protected source changed')
    summary = {}
    for group in ('known', 'unseen', 'nonperson', 'homonym', 'alias', 'known_correction'):
        subset = [row for row in rows if row['case']['group'] == group]
        summary[group] = {'cases': len(subset),
                          'current_writes': sum(bool(row['observed']['result'].get('current_write')) for row in subset),
                          'correct_writes': sum(row['score'].get('correct_current_write', False) for row in subset),
                          'false_history_recorded': sum(row['score'].get('false_history_recorded', False) for row in subset),
                          'deferred': sum(row['observed']['action'] == 'defer' for row in subset),
                          'cursor_changed': sum(row['before']['cursor'] != row['after']['cursor'] for row in subset),
                          'file_changed': sum(row['file_changed'] for row in subset)}
    result = {'summary': summary, 'rows': rows, 'source_sha256': hashes,
              'working_sha256': runtime.sha(runtime.WORKING_CHECKPOINT),
              'seconds': time.perf_counter() - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Hand-authored short examples, based on previously observed names and failures.',
                              'Sequential execution: a false write can affect later observations.',
                              'Expected deferral for ambiguous or unseen cases is a fixed experimental policy.',
                              'Snapshot covers cursor and four current reads; file digest covers persisted file bytes, not all in-memory state.',
                              'Source and quality supplied as direct; no real-world identity or authorization claims.',
                              'No independent reload, crash injection, open-domain language or generalization evaluated.']}
    (OUT / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                     encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
