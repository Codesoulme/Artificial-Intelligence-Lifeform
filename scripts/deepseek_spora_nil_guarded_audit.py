"""Opt-in enrolled-name veto against the isolated NIL write audit cases."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch

from scripts import deepseek_spora_runtime_chat as runtime
from scripts.deepseek_named_binding_probe import KEYS, NAMES
from scripts.deepseek_spora_interleaved_natural_transaction import HEADS, SOURCE, score_observation, snapshot, source_paths
from scripts.deepseek_spora_natural_observation_transaction_pilot import POLICY_ID, build_components, parse_candidate
from scripts.deepseek_spora_nil_write_audit import OUT as BASELINE, cases
from scripts.spora_unknown_state_probe import fresh_controlled_state
from spora.identity_fingerprints import IdentityFingerprints
from spora.identity_read_guard import IdentityReadGuard

OUT = ROOT / 'runs/deepseek-spora-nil-guarded-audit-20261116'


def main():
    OUT.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {**source_paths(), 'baseline_result': BASELINE / 'result.json'}
    hashes = {name: runtime.sha(path) for name, path in paths.items()}
    baseline = json.loads(paths['baseline_result'].read_text(encoding='utf-8'))
    if (hashes['base'] != runtime.WEIGHT_SHA
            or any(baseline['source_sha256'][name] != hashes[name] for name in source_paths())
            or [row['case'] for row in baseline['rows']] != cases()):
        raise ValueError('Baseline inputs or cases mismatch')
    runtime.CHECKPOINT = SOURCE
    runtime.WORKING_CHECKPOINT = OUT / 'working-individual.pt'
    chat = runtime.load_chat(natural_write_heads_path=HEADS)
    chat.state = fresh_controlled_state(chat.organism)
    components = build_components(chat)
    fingerprints = IdentityFingerprints(chat.organism.config.key_count)
    for index in (0, 1, 4):
        fingerprints.bind(KEYS[index], NAMES[index])
    guard = IdentityReadGuard(fingerprints, chat.tokenizer)
    rows = []
    for case in cases():
        before = snapshot(chat)
        before_file = runtime.sha(runtime.WORKING_CHECKPOINT) if runtime.WORKING_CHECKPOINT.exists() else None
        parsed = parse_candidate(chat, case['text'], components, identity_guard=guard)
        candidate, gate = parsed.pop('candidate'), parsed.pop('gate')
        result = chat.observe_candidate(candidate, calibrated_gate=gate, policy_id=POLICY_ID)
        observed = {**parsed, 'action': result.get('action', 'written'), 'result': result}
        after_file = runtime.sha(runtime.WORKING_CHECKPOINT) if runtime.WORKING_CHECKPOINT.exists() else None
        after = snapshot(chat)
        rows.append({'case': case, 'observed': observed, 'score': score_observation(case, observed),
                     'before': before, 'after': after, 'file_changed': before_file != after_file})
        print(json.dumps({'step': len(rows), 'group': case['group'], 'action': observed['action'],
                          'identity_ok': observed['identity_guard_ok'], 'file_changed': rows[-1]['file_changed']},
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
              'limitations': ['Same already inspected authored examples, manually enrolled exact names.',
                              'Sequential execution; false writes can affect later cases.',
                              'Exact extracted-name match does not guarantee complete span, identity or authorization.',
                              'File checksum detects persisted file changes, not every in-memory tensor.',
                              'No independent reload, crash injection or open-domain assessment.']}
    (OUT / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                     encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
