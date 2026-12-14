"""Development-only transfer of the frozen dual-field pointer to journal-backed revision pairs."""

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_spora_revision_pairs import (
    CASES, FROZEN, PARENT_PROFILE, PROBE_SETTINGS, bindings, evaluate_read, exposures,
    file_sha256, journal_path, lexical, load_chat, load_journal, p95, probes, read,
    regressions, replay_checks, revision_evidence, save,
)
from scripts.prepare_spora_growth_blind import anonymize, write_review


TRIAL = ROOT / 'runs/research/spora-revision-pairs-v3-20261214'
READER = ROOT / 'runs/spora-dual-version-reply-v1'
PINS = {
    TRIAL / 'manifest.json': '91443080cc2e6cbdf069640ac78d727747f351dc3a098484c7a6c496636bcd00',
    READER / 'result.json': '50cdcf95dee7886c5b5bc5ed6635b92466760573e07a5f6e484fa50ce0b6228c',
    TRIAL / 'development-layout/answers.jsonl': '311b98b5fa1b99bdee661993c5b26ade9f6eec309f8638b4e8033ae3021dc099',
}
ARMS = ('native', 'pointer', 'context_pointer')


def verify_sources():
    for path, digest in PINS.items():
        if file_sha256(path) != digest:
            raise ValueError(f'Frozen reference changed: {path}')
    manifest = read(TRIAL / 'manifest.json')
    if bindings() != manifest['inputs']:
        raise ValueError('Revision implementation drift')
    metadata = read(READER / 'result.json')
    sources = {ROOT / k: v for k, v in metadata['sources'].items()}
    sources[READER / 'head.pt'] = metadata['head_sha256']
    for path, digest in sources.items():
        if file_sha256(path) != digest:
            raise ValueError(f'Incompatible reader source: {path}')
    scripts = (Path(__file__), ROOT / 'scripts/audit_spora_dual_version_reply.py',
               ROOT / 'spora/research_versioned_memory_pointer.py', ROOT / 'scripts/deepseek_addressed_read.py')
    return {str(p): file_sha256(p) for p in scripts} | {str(p): d for p, d in {**PINS, **sources}.items()}


def load_pointer(chat, data):
    import torch
    from scripts.audit_spora_dual_version_reply import training_rows, VersionReplyActions

    rows = training_rows(chat.tokenizer)
    if len(rows) != read(READER / 'result.json')['training_rows']:
        raise ValueError('Training recipe mismatch')
    corpus = '\n'.join(q + '\n' + chat.tokenizer.decode(tail) for q, tail, _, _ in rows)
    for _, name, homes, jobs in data['people']:
        if any(value in corpus for value in [name, *homes, *jobs]):
            raise ValueError('Name or value appears in reconstructed training rows')
    if any(p['question'] in corpus for p in probes(data)):
        raise ValueError('Development question occurred in reconstructed training rows')
    scaffold = sorted({v for _, _, actions, _ in rows for kind, v in actions if kind == 'text'})
    state = torch.load(READER / 'head.pt', map_location='cpu', weights_only=True)
    if state['scaffold_tokens'].tolist() != scaffold:
        raise ValueError('Incompatible training token set')
    head = VersionReplyActions(chat.base.config.hidden_size, scaffold, slots=2)
    head.load_state_dict(state, strict=True)
    return head.requires_grad_(False).eval().to(chat.base.device)


def memory_tensors(tokenizer, evidence, device):
    import torch

    records = evidence.get('records', ())
    if (evidence.get('kind') != 'structured_revision_pair' or len(records) != 2
            or records[0]['revision'] == records[1]['revision']
            or any(r[k] != evidence[k] for r in records for k in ('identity_text', 'key', 'relation_label'))):
        raise ValueError('Expected a verified two-version address')
    memories = []
    for record in records:
        value = record['fact_text']
        ids = tokenizer.encode(value, add_special_tokens=False)
        if not ids or tokenizer.decode(ids) != value or set(ids).intersection(tokenizer.all_special_ids):
            raise ValueError('Invalid fact span')
        memories.append(torch.tensor(ids, device=device, dtype=torch.long))
    return tuple(memories)


def answer(chat, head, question, arm):
    from scripts.audit_spora_dual_version_reply import reply

    chat.free_history.clear()
    start = time.perf_counter()
    evidence = revision_evidence(chat, question, allow_pair=True, include_miss=True)
    if (evidence or {}).get('kind') != 'structured_revision_pair':
        return {'evidence': evidence, 'route': 'unchanged', 'ms': 1000 * (time.perf_counter() - start)}
    if arm == 'native':
        result = chat.free_answer(question, structural_evidence=evidence,
                                  **{**PROBE_SETTINGS, 'structural_evidence_copy': False})
    else:
        memories = memory_tensors(chat.tokenizer, evidence, chat.base.device)
        prompt = question
        if arm == 'context_pointer':
            messages = chat._free_messages(question, include_system=True, provenance_mode='off',
                         structural_evidence=evidence, structural_history_mode='none',
                         structural_evidence_position='after_question')
            if len(messages) != 1 or messages[0]['role'] != 'user':
                raise ValueError('Unexpected history or system prompt')
            prompt = messages[0]['content']
        result = reply(chat.base, chat.tokenizer, head, prompt, memories, memory_fraction=.95,
                       max_new_tokens=PROBE_SETTINGS['max_new_tokens'], require_coverage=False, complete_on_eos=False)
        result['ended'] = result['token_ids'][-1] == chat.tokenizer.eos_token_id
    return {'evidence': evidence, 'route': arm, 'result': result, 'ms': 1000 * (time.perf_counter() - start)}


def run(output):
    import torch

    inputs = verify_sources()
    data = read(CASES)['development']
    manifest = read(TRIAL / 'manifest.json')
    output.mkdir(exist_ok=False)
    profile = output / 'isolated.pt'
    shutil.copyfile(TRIAL / 'development.pt', profile)
    shutil.copyfile(journal_path(TRIAL / 'development.pt'), journal_path(profile))
    history = load_journal(journal_path(profile), file_sha256(profile))
    if file_sha256(profile) != FROZEN[PARENT_PROFILE] or history['digest'] != manifest['journals']['development']:
        raise ValueError('Profile mismatch')
    events = [e['event'] for e in history['events']]
    if [(e['entity'], e['relation'], e['identity_text'], e['fact_text'], e['replace_existing'])
            for e in events[3:]] != list(exposures(data)):
        raise ValueError('Unexpected history')
    chat = load_chat(profile)
    head = load_pointer(chat, data)
    checks = replay_checks(chat, profile)
    regression = regressions(chat, data)
    if len(checks) != 15 or not all(c['passed'] for c in checks) or not all(r['unchanged'] for r in regression):
        raise ValueError('Replay or single-read regression')
    previous = [json.loads(line) for line in (TRIAL / 'development-layout/answers.jsonl').read_text('utf-8').splitlines()]
    reference = {r['probe']['question']: r['result']['answer'] for r in previous
                 if not r['settings']['structural_evidence_copy']}
    expected, controls = {}, []
    results = {arm: {} for arm in ARMS}
    torch.cuda.reset_peak_memory_stats()
    with (output / 'answers.jsonl').open('x', encoding='utf-8') as stream:
        for i, probe in enumerate(probes(data)):
            question = probe['question']
            if 'reason' in probe:
                row = answer(chat, head, question, 'pointer')
                if row['route'] != 'unchanged' or not evaluate_read(probe, row['evidence'], events):
                    raise ValueError('Inappropriate pointer activation')
                controls.append({'question': question, **row})
                continue
            key = ('development', i)
            expected[key] = ({'entity_key': probe['key']}, probe)
            offset = len(expected) % len(ARMS)
            for arm in ARMS[offset:] + ARMS[:offset]:
                row = answer(chat, head, question, arm)
                if not evaluate_read(probe, row['evidence'], events):
                    raise ValueError('Wrong selected versions')
                text = row['result']['answer']
                if arm == 'native' and text != reference[question]:
                    raise ValueError('Unmodified reference response changed')
                row.update(lexical(probe, text))
                results[arm][key] = row
                stream.write(json.dumps({'probe': probe, **row}, ensure_ascii=False) + '\n')
                stream.flush()
            print(question, [results[a][key]['ordered_once'] for a in ARMS], flush=True)
    if len(expected) != 8 or len(controls) != 12 or inputs != verify_sources() or bindings() != manifest['inputs']:
        raise ValueError('Incomplete or changed experiment')
    if file_sha256(profile) != FROZEN[PARENT_PROFILE] or file_sha256(journal_path(profile)) != history['digest']:
        raise ValueError('Read-only run mutated its state')
    summary = {}
    for arm, group in results.items():
        summary[arm] = {field: sum(r[field] for r in group.values()) for field in ('both', 'ordered_once', 'extra')}
        summary[arm]['p95_ms'] = p95([r['ms'] for r in group.values()])
        if arm != 'native':
            summary[arm]['ended'] = sum(r['result']['ended'] for r in group.values())
    digest = file_sha256(output / 'answers.jsonl')
    for arm in ARMS[1:]:
        pairs, mapping = anonymize(expected, {a: results[a] for a in ('native', arm)}, events)
        write_review(output / ('review-' + arm), {'answers': digest, 'journal': history['digest']}, pairs, mapping)
    save(output / 'result.json', {'scope': 'synthetic_development_only', 'publishable': False, 'reviewed': False,
         'summary': summary, 'controls': controls, 'regression': regression, 'replay': checks, 'inputs': inputs,
         'peak_gpu_bytes': torch.cuda.max_memory_allocated(), 'journal_sha256': history['digest'],
         'answers_sha256': digest, 'memory_fraction': .95, 'force_coverage': False})
    print(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    run(parser.parse_args().output.resolve())
