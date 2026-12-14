"""Isolated write replay using a predicted multi-type subject span."""
import json
import argparse
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch
from torch import nn

from scripts import deepseek_spora_runtime_chat as runtime
from scripts.deepseek_named_binding_probe import KEYS, NAMES
from scripts.deepseek_spora_general_subject_locator import OUT as LOCATOR, extract, pack
from scripts.deepseek_spora_interleaved_natural_transaction import HEADS, SOURCE, score_observation, snapshot, source_paths
from scripts.deepseek_spora_joint_span_probe import SpanSelector
from scripts.deepseek_spora_natural_observation_transaction_pilot import POLICY_ID, build_components, parse_candidate, route
from scripts.deepseek_spora_natural_write_span_diagnostic import selected_text
from scripts.deepseek_spora_nil_write_audit import cases
from scripts.deepseek_spora_subject_guard_transaction import OUT as BASELINE
from scripts.deepseek_spora_subject_span_type_probe import OUT as TYPE
from scripts.spora_unknown_state_probe import fresh_controlled_state
from spora.identity_fingerprints import IdentityFingerprints
from spora.identity_read_guard import IdentityReadGuard
from spora.research_context_span import ContextSpanSelector

OUT = ROOT / 'runs/deepseek-spora-general-locator-transaction-20261116'


def combine_gate(gate, *, address_ok, identity_ok, probability):
    if not isinstance(gate, dict) or not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError('Invalid gate or probability')
    return {**gate, 'authorized': bool(gate.get('authorized') is True and address_ok and identity_ok
                                       and probability >= .5)}


def legacy_guard_agrees(parsed, address):
    return (parsed.get('identity_guard_ok') is True and parsed.get('address_ok') is True
            and isinstance(address, list) and parsed.get('predicted_address') == address)


def locator_consensus(first, second):
    return (isinstance(first, torch.Tensor) and isinstance(second, torch.Tensor)
            and first.dtype == torch.bool and second.dtype == torch.bool
            and first.ndim == 1 and second.shape == first.shape
            and bool(first.any()) and torch.equal(first, second))


def main(*, locator_dir=LOCATOR, output=OUT, parent_dir=None, trial_cases=None, require_legacy_guard=False,
         context_locator=False, consensus_dir=None):
    output.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {**source_paths(), 'locator': locator_dir / 'head.pt', 'locator_report': locator_dir / 'result.json',
             'type': TYPE / 'head.pt', 'type_report': TYPE / 'result.json',
             'baseline': BASELINE / 'result.json'}
    if parent_dir is not None:
        paths['locator_parent'] = parent_dir / 'head.pt'
    if consensus_dir is not None:
        paths['consensus'] = consensus_dir / 'head.pt'
        paths['consensus_report'] = consensus_dir / 'result.json'
    hashes = {name: runtime.sha(path) for name, path in paths.items()}
    locator_data = torch.load(paths['locator'], map_location='cpu', weights_only=True)
    type_data = torch.load(paths['type'], map_location='cpu', weights_only=True)
    locator_report = json.loads(paths['locator_report'].read_text(encoding='utf-8'))
    type_report = json.loads(paths['type_report'].read_text(encoding='utf-8'))
    baseline = json.loads(paths['baseline'].read_text(encoding='utf-8'))
    if (hashes['base'] != runtime.WEIGHT_SHA or hashes['locator'] != locator_report['head_sha256']
            or hashes['type'] != type_report['head_sha256']
            or any(locator_data['source_sha256'][key] != hashes[key] for key in source_paths())
            or any(type_data['source_sha256'][key] != hashes[key] for key in source_paths())
            or any(baseline['source_sha256'][key] != hashes[key] for key in source_paths())
            or (parent_dir is not None and locator_data.get('parent_sha256') != hashes['locator_parent'])
            or [row['case'] for row in baseline['rows']] != cases()):
        raise ValueError('Candidate or source mismatch')
    consensus_data = None
    if consensus_dir is not None:
        consensus_data = torch.load(paths['consensus'], map_location='cpu', weights_only=True)
        consensus_report = json.loads(paths['consensus_report'].read_text(encoding='utf-8'))
        if (hashes['consensus'] != consensus_report['head_sha256']
                or any(consensus_data['source_sha256'][key] != hashes[key] for key in source_paths())):
            raise ValueError('Consensus source mismatch')
    runtime.CHECKPOINT = SOURCE
    runtime.WORKING_CHECKPOINT = output / 'working-individual.pt'
    chat = runtime.load_chat(natural_write_heads_path=HEADS)
    chat.state = fresh_controlled_state(chat.organism)
    components = build_components(chat)
    _, _, binding, _, _, _, _, bases = components
    fingerprints = IdentityFingerprints(chat.organism.config.key_count)
    for index in (0, 1, 4):
        fingerprints.bind(KEYS[index], NAMES[index])
    identity = IdentityReadGuard(fingerprints, chat.tokenizer)
    width = locator_data['state']['start.weight'].shape[1]
    if context_locator:
        locator = ContextSpanSelector(width, rank=locator_data['rank']).eval()
    else:
        locator = SpanSelector(width).eval()
    locator.load_state_dict(locator_data['state'], strict=True)
    consensus = None
    if consensus_data is not None:
        consensus = SpanSelector(consensus_data['state']['start.weight'].shape[1]).eval()
        consensus.load_state_dict(consensus_data['state'], strict=True)
    type_head = nn.Linear(type_data['state']['weight'].shape[1], 1).eval()
    type_head.load_state_dict(type_data['state'], strict=True)
    rows = []
    for case in cases() if trial_cases is None else trial_cases:
        before = snapshot(chat)
        before_sha = runtime.sha(runtime.WORKING_CHECKPOINT) if runtime.WORKING_CHECKPOINT.exists() else None
        item = extract(chat, [{'text': case['text'], 'label': None}])[0]
        x, mask, _, _ = pack([item])
        with torch.inference_mode():
            choice = int(locator(x, mask).argmax())
        selected = torch.zeros(len(item['mask']), dtype=torch.bool)
        if choice:
            left, right = divmod(choice - 1, x.shape[1])
            selected[left:right + 1] = True
        consensus_ok = None
        if consensus is not None:
            with torch.inference_mode():
                other_choice = int(consensus(x, mask).argmax())
            other = torch.zeros_like(selected)
            if other_choice:
                left, right = divmod(other_choice - 1, x.shape[1])
                other[left:right + 1] = True
            consensus_ok = locator_consensus(selected, other)
        text = selected_text(case['text'], selected, item['offsets'], item['start']) if choice else None
        probability, address, similarities, address_ok, identity_ok = None, None, None, False, False
        if text is not None:
            vectors = item['vectors'].unsqueeze(0)
            selected_batch = selected.unsqueeze(0)
            with torch.inference_mode():
                sentence = route.pool(vectors, item['mask'].unsqueeze(0))
                subject = route.pool(vectors, selected_batch)
                probability = float(type_head(torch.cat([sentence, subject], dim=-1)).sigmoid().item())
                projection = route.pooled(vectors, selected_batch).cpu()
                indices, similarity = route.predict(projection, binding['weights'], bases)
            address, similarities = indices[0].tolist(), similarity[0].tolist()
            address_ok = address[0] == address[1] and min(similarities) >= binding['threshold']
            identity_ok = bool(address_ok and identity.authorize(case['text'], selected, address[0]))
        parsed = parse_candidate(chat, case['text'], components,
                                 identity_guard=identity if require_legacy_guard else None)
        legacy_agrees = legacy_guard_agrees(parsed, address) if require_legacy_guard else None
        candidate, gate = parsed.pop('candidate'), parsed.pop('gate')
        candidate = replace(candidate, subject_key=address[0] if address_ok else None)
        combined = combine_gate(gate, address_ok=address_ok,
                                identity_ok=(identity_ok and (legacy_agrees if require_legacy_guard else True)
                                             and (consensus_ok if consensus is not None else True)),
                                probability=probability if probability is not None else 0.)
        result = chat.observe_candidate(candidate, calibrated_gate=combined, policy_id=POLICY_ID)
        observed = {**parsed, 'predicted_address': address, 'address_ok': address_ok,
                    'action': result.get('action', 'written'), 'result': result,
                    'selected_text': text, 'identity_ok': identity_ok, 'consensus_ok': consensus_ok,
                    'legacy_guard_agrees': legacy_agrees, 'address_scores': similarities,
                    'person_probability': probability}
        after_sha = runtime.sha(runtime.WORKING_CHECKPOINT) if runtime.WORKING_CHECKPOINT.exists() else None
        rows.append({'case': case, 'observed': observed, 'score': score_observation(case, observed),
                     'before': before, 'after': snapshot(chat), 'file_changed': before_sha != after_sha})
        print(json.dumps({'step': len(rows), 'group': case['group'], 'action': observed['action'],
                          'selected': text}, ensure_ascii=False), flush=True)
    if any(runtime.sha(path) != hashes[name] for name, path in paths.items()):
        raise ValueError('Protected source changed')
    summary = {}
    for group in ('known', 'unseen', 'nonperson', 'homonym', 'alias', 'known_correction'):
        subset = [row for row in rows if row['case']['group'] == group]
        summary[group] = {'cases': len(subset),
                          'correct_writes': sum(row['score'].get('correct_current_write', False) for row in subset),
                          'incorrect_or_unverified_current_write': sum(
                              row['score'].get('incorrect_or_unverified_current_write', False) for row in subset),
                          'incorrect_or_unverified_history_recorded': sum(
                              row['score'].get('incorrect_or_unverified_history_recorded', False) for row in subset),
                          'false_history_recorded': sum(row['score'].get('false_history_recorded', False) for row in subset),
                          'deferred': sum(row['observed']['action'] == 'defer' for row in subset),
                          'cursor_changed': sum(row['before']['cursor'] != row['after']['cursor'] for row in subset),
                          'file_changed': sum(row['file_changed'] for row in subset)}
    result = {'summary': summary, 'rows': rows, 'source_sha256': hashes,
              'working_sha256': runtime.sha(runtime.WORKING_CHECKPOINT) if runtime.WORKING_CHECKPOINT.exists() else None,
              'seconds': time.perf_counter() - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Small previously examined cases with manually enrolled names.',
                              'Consensus heads share model features and may share errors; agreement does not prove identity.',
                              'Old parser gate remains required; candidate locator only adds vetoes and new address.',
                              'Type threshold is uncalibrated; exact span matching does not establish real identity.',
                              'Sequential writes can change later state; no restart or crash injection.',
                              'No independent open-domain or broad natural language evaluation.']}
    (output / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                     encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--near-name-replay', action='store_true', help='Use the isolated near-name candidate')
    parser.add_argument('--new-challenge', action='store_true', help='Use new authored transaction examples')
    parser.add_argument('--require-legacy-guard', action='store_true', help='Require independently checked legacy address')
    parser.add_argument('--diverse-locator', action='store_true', help='Use the isolated diverse near-name candidate')
    args = parser.parse_args()
    if args.new_challenge and not args.near_name_replay:
        parser.error('--new-challenge requires --near-name-replay')
    if args.require_legacy_guard and not args.new_challenge:
        parser.error('--require-legacy-guard requires --new-challenge')
    if args.diverse_locator and (not args.near_name_replay or not args.new_challenge or args.require_legacy_guard):
        parser.error('--diverse-locator requires --near-name-replay --new-challenge without --require-legacy-guard')
    if args.near_name_replay:
        from scripts.deepseek_spora_near_name_replay import OUT as NEAR
        if args.new_challenge:
            from scripts.deepseek_spora_near_name_challenge import cases as challenge_cases
            if args.diverse_locator:
                main(locator_dir=ROOT / 'runs/deepseek-spora-near-name-diverse-20261116',
                     output=ROOT / 'runs/deepseek-spora-near-name-diverse-transaction-20261116',
                     parent_dir=NEAR, trial_cases=challenge_cases())
            else:
                output_name = ('deepseek-spora-near-name-challenge-dual-guard-20261116'
                               if args.require_legacy_guard else 'deepseek-spora-near-name-challenge-20261116')
                main(locator_dir=NEAR, output=ROOT / 'runs' / output_name,
                     parent_dir=LOCATOR, trial_cases=challenge_cases(),
                     require_legacy_guard=args.require_legacy_guard)
        else:
            main(locator_dir=NEAR, output=ROOT / 'runs/deepseek-spora-near-name-transaction-20261116',
                 parent_dir=LOCATOR)
    else:
        main()
