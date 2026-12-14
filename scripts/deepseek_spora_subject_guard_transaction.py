"""Isolated combination of experimental type and enrolled-name write vetoes."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch
from torch import nn

from scripts import deepseek_spora_runtime_chat as runtime
from scripts.deepseek_named_binding_probe import KEYS, NAMES
from scripts.deepseek_spora_interleaved_natural_transaction import HEADS, SOURCE, score_observation, snapshot, source_paths
from scripts.deepseek_spora_natural_observation_transaction_pilot import POLICY_ID, build_components, parse_candidate, route
from scripts.deepseek_spora_nil_guarded_audit import OUT as GUARDED
from scripts.deepseek_spora_nil_write_audit import cases
from scripts.deepseek_spora_subject_type_probe import OUT as TYPE
from scripts.spora_unknown_state_probe import fresh_controlled_state
from spora.identity_fingerprints import IdentityFingerprints
from spora.identity_read_guard import IdentityReadGuard

OUT = ROOT / 'runs/deepseek-spora-subject-guard-transaction-20261116'


def apply_type_veto(gate, probability):
    if not 0 <= probability <= 1:
        raise ValueError('Invalid subject type probability')
    result = dict(gate)
    if probability < .5:
        result['authorized'] = False
    return result


def main():
    OUT.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {**source_paths(), 'type': TYPE / 'head.pt', 'type_report': TYPE / 'result.json',
             'guarded_result': GUARDED / 'result.json'}
    hashes = {name: runtime.sha(path) for name, path in paths.items()}
    type_report = json.loads(paths['type_report'].read_text(encoding='utf-8'))
    guarded = json.loads(paths['guarded_result'].read_text(encoding='utf-8'))
    saved = torch.load(paths['type'], map_location='cpu', weights_only=True)
    if (hashes['base'] != runtime.WEIGHT_SHA or hashes['type'] != type_report['head_sha256']
            or any(saved['source_sha256'][name] != hashes[name] for name in source_paths())
            or any(guarded['source_sha256'][name] != hashes[name] for name in source_paths())
            or [row['case'] for row in guarded['rows']] != cases()):
        raise ValueError('Source or case provenance mismatch')
    runtime.CHECKPOINT = SOURCE
    runtime.WORKING_CHECKPOINT = OUT / 'working-individual.pt'
    chat = runtime.load_chat(natural_write_heads_path=HEADS)
    chat.state = fresh_controlled_state(chat.organism)
    components = build_components(chat)
    fingerprints = IdentityFingerprints(chat.organism.config.key_count)
    for index in (0, 1, 4):
        fingerprints.bind(KEYS[index], NAMES[index])
    guard = IdentityReadGuard(fingerprints, chat.tokenizer)
    head = nn.Linear(saved['state']['weight'].shape[1], 1).eval()
    head.load_state_dict(saved['state'], strict=True)
    rows = []
    for case in cases():
        before = snapshot(chat)
        before_sha = runtime.sha(runtime.WORKING_CHECKPOINT) if runtime.WORKING_CHECKPOINT.exists() else None
        batch = [{'text': case['text'], 'start': 0, 'end': 0, 'positive': True}]
        vectors, masks, _, _ = route.feature_batch(chat.base, chat.tokenizer, batch)
        with torch.inference_mode():
            probability = float(head(route.pool(vectors, masks)).sigmoid().item())
        parsed = parse_candidate(chat, case['text'], components, identity_guard=guard)
        candidate, gate = parsed.pop('candidate'), parsed.pop('gate')
        result = chat.observe_candidate(candidate, calibrated_gate=apply_type_veto(gate, probability), policy_id=POLICY_ID)
        observed = {**parsed, 'action': result.get('action', 'written'), 'result': result,
                    'person_probability': probability}
        after_sha = runtime.sha(runtime.WORKING_CHECKPOINT) if runtime.WORKING_CHECKPOINT.exists() else None
        rows.append({'case': case, 'observed': observed, 'score': score_observation(case, observed),
                     'before': before, 'after': snapshot(chat), 'file_changed': before_sha != after_sha})
        print(json.dumps({'step': len(rows), 'group': case['group'], 'action': observed['action'],
                          'person_probability': probability}, ensure_ascii=False), flush=True)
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
              'limitations': ['Previously inspected hand-authored cases and manually enrolled names.',
                              'Type model trained on small synthetic dataset; threshold .5 not calibrated.',
                              'Sequential writes, not independent trials; no restart or crash injection.',
                              'Exact span matching does not prove identity; type decision does not prove factual truth.',
                              'No generalization, authorization or complete tensor state guarantee.']}
    (OUT / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                     encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
