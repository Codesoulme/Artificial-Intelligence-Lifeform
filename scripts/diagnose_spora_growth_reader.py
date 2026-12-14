"""Development-only paired intervention: change evidence selection, not generation."""

import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_spora_growth_structural_case_suite import PROBE_SETTINGS, read_manifest, score_probe
from spora.growth_evaluation import file_sha256
from spora.structural_journal import journal_path, load_journal


def oracle_record(chat, events, payload, probe):
    expected = probe['expected_evidence']
    entity = payload['entity_key']
    relation = expected['relation']
    matches = [event for event in events if event['entity'] == entity and event['relation'] == relation
               and event['fact_text'] == expected['fact_text']]
    if len(matches) != 1:
        raise ValueError('No unique supporting journal event')
    revision = matches[0]['revision_after']
    record = chat.read_structured_relation(entity, relation, as_of_revision=revision)
    if (not record or record['revision'] != revision or record['identity_text'] != payload['identity']
            or record['fact_text'] != expected['fact_text']):
        raise ValueError('Historical record did not round-trip')
    return {'key': entity, 'slot': record['slot'], 'revision': revision, 'identity_text': record['identity_text'],
            'relation_label': relation, 'relation_temporal': expected['temporal'],
            'fact_text': record['fact_text'], 'answer': record['fact_text']}


def name_intervention(chat, probe, evidence, identities):
    original = evidence['identity_text']
    if (probe['question'].count(original) != 1 or len(identities) != 2
            or original not in identities or len(set(identities)) != 2):
        raise ValueError('Requires a two-name development pair with one explicit mention')
    variants = []
    for name in identities:
        question = probe['question'].replace(original, name)
        # Use only reader-visible fields; the swapped name is not a stored event.
        context = {field: evidence[field] for field in ('answer', 'relation_temporal', 'revision')}
        context['identity_text'] = name
        for copy in (True, False):
            settings = {**PROBE_SETTINGS, 'structural_evidence_copy': copy}
            chat.free_history.clear()
            result = chat.free_answer(question, structural_evidence=context, **settings)
            answer = result['answer']
            fragments = probe['required_answer_fragments']
            variants.append({'question': question, 'identity': name, 'synthetic_swap': name != original,
                             'copy': copy, 'answer': answer,
                             'fragment_match': bool(fragments) and all(f in answer for f in fragments)})
    return variants


def run(trial, output, *, swap_names=False):
    from scripts.deepseek_spora_runtime_chat import attach_structural_selector, load_structural_free_chat

    source = trial / 'observation.json'
    evaluation = json.loads((trial / 'evaluation.json').read_text(encoding='utf-8'))
    if file_sha256(source) != evaluation['observation']['sha256']:
        raise ValueError('Observation mismatch')
    observation = json.loads(source.read_text(encoding='utf-8'))
    spec = observation['candidate']
    components = {c['name']: c for c in spec['components']}
    development = observation['cases']['development']['artifact']
    selector = components['structural_selector']
    for item in (development, selector, spec, components['structural_journal']):
        if file_sha256(item['path']) != item['sha256']:
            raise ValueError('Changed input')
    manifest = read_manifest(development['path'])
    if (manifest['split'] != 'development' or manifest['sealed'] is not False
            or any(case['split'] != 'development' for case in manifest['cases'])):
        raise ValueError('Development cases only')
    output.mkdir(exist_ok=False)
    profile = output / 'isolated.pt'
    shutil.copyfile(spec['path'], profile)
    shutil.copyfile(components['structural_journal']['path'], journal_path(profile))
    history = load_journal(journal_path(profile), file_sha256(profile))
    events = [item['event'] for item in history['events']]
    chat = load_structural_free_chat(checkpoint=profile, device='cuda', journal=True, chunked_relations=True)
    attach_structural_selector(chat, selector['path'], gain=16.0)
    rows = []
    identities = [case['payload']['identity'] for case in manifest['cases']]
    for case in manifest['cases']:
        payload = case['payload']
        for probe in payload['probes']:
            if probe.get('expected_evidence') is None:
                continue
            question = probe['question']
            evidence = oracle_record(chat, events, payload, probe)
            row = {'case': case['case_id'], 'probe': probe['probe_id'], 'question': question}
            if swap_names:
                row['development_record'] = evidence
                row['variants'] = name_intervention(chat, probe, evidence, identities)
                rows.append(row)
                print(question, [v['fragment_match'] for v in row['variants']], flush=True)
                continue
            chat.free_history.clear()
            baseline = chat.free_answer_with_structured_memory(question, **PROBE_SETTINGS)
            chat.free_history.clear()
            oracle = chat.free_answer(question, structural_evidence=evidence, **PROBE_SETTINGS)
            for arm, result in [('baseline', baseline), ('oracle', oracle)]:
                row[arm] = {'result': result, **score_probe(probe, result, payload['entity_key'])}
            if not row['oracle']['evidence_ok']:
                raise ValueError('Intervention did not reach reader')
            rows.append(row)
            print(question, baseline['answer'], oracle['answer'], flush=True)
    if (not rows or file_sha256(profile) != spec['sha256']
            or file_sha256(journal_path(profile)) != components['structural_journal']['sha256']):
        raise ValueError('Empty diagnosis or modified state')
    report = {'format': 'development_oracle_diagnostic_v1', 'publishable': False, 'swap_names': swap_names,
              'observation': evaluation['observation'], 'development': development,
              'settings': PROBE_SETTINGS, 'script_sha256': file_sha256(__file__), 'rows': rows}
    (output / 'diagnosis.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--swap-names', action='store_true')
    args = parser.parse_args()
    run(args.trial, args.output, swap_names=args.swap_names)
