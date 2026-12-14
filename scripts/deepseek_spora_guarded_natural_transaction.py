"""Compare an opt-in exact-span veto on isolated natural observations.

Names are explicitly enrolled by the experiment. This is not authentication,
and a truncated span can still accidentally match an enrolled name.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch

from scripts import deepseek_spora_runtime_chat as runtime
from scripts.deepseek_named_binding_probe import KEYS, NAMES
from scripts.deepseek_spora_interleaved_natural_transaction import (
    PEOPLE, ask, make_cases, score_observation, snapshot, source_paths,
)
from scripts.deepseek_spora_natural_observation_transaction_pilot import (
    POLICY_ID, build_components, parse_candidate,
)
from scripts.spora_unknown_state_probe import fresh_controlled_state
from spora.identity_fingerprints import IdentityFingerprints
from spora.identity_read_guard import IdentityReadGuard

OUT = ROOT / 'runs/deepseek-spora-guarded-natural-transaction-20261116'
SOURCE = ROOT / 'runs/deepseek-spora-output-v2-checkpoint-20261111/individual-with-output-v2.pt'
HEADS = ROOT / 'runs/deepseek-spora-natural-write-coverage-retrain-20261113/heads.pt'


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
    components = build_components(chat)
    fingerprints = IdentityFingerprints(chat.organism.config.key_count)
    for index in PEOPLE:
        fingerprints.bind(KEYS[index], NAMES[index])
    guard = IdentityReadGuard(fingerprints, chat.tokenizer)
    rows = []
    for case in make_cases():
        before = snapshot(chat)
        parsed = parse_candidate(chat, case['text'], components, identity_guard=guard)
        candidate = parsed.pop('candidate')
        gate = parsed.pop('gate')
        result = chat.observe_candidate(candidate, calibrated_gate=gate, policy_id=POLICY_ID)
        observed = {**parsed, 'action': result.get('action', 'written'), 'result': result}
        after = snapshot(chat)
        rows.append({'case': case, 'observed': observed, 'score': score_observation(case, observed),
                     'before': before, 'after': after})
        print(json.dumps({'step': len(rows), 'kind': case['kind'], 'action': observed['action'],
                          'identity_ok': observed['identity_guard_ok']}, ensure_ascii=False), flush=True)
    answers = ask(chat)
    if any(runtime.sha(path) != hashes[name] for name, path in paths.items()):
        raise ValueError('Protected source changed')
    positives = [row for row in rows if row['case']['index'] is not None]
    negatives = [row for row in rows if row['case']['index'] is None]
    summary = {'positive_cases': len(positives),
               'correct_current_writes': sum(row['score']['correct_current_write'] for row in positives),
               'negative_cases': len(negatives),
               'negative_current_writes': sum(row['score']['false_current_write'] for row in negatives),
               'negative_state_changed': sum(row['before'] != row['after'] for row in negatives),
               'read_exact_and_key_correct': sum(row['exact'] and row['correct_key'] for row in answers)}
    result = {'summary': summary, 'rows': rows, 'answers': answers, 'snapshot': snapshot(chat),
              'source_sha256': hashes, 'seconds': time.perf_counter() - started,
              'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Small previously used cases; explicit name enrollment is supplied by the test.',
                              'Exact extracted-span agreement cannot prove completeness or real-world identity.',
                              'No independent broad evaluation, crash test, or open-domain claim.']}
    (OUT / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                     encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
