"""Export paired answers for independent review against the post-update timeline."""

import argparse
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_spora_growth_structural_case_suite import score_probe
from spora.growth_evaluation import file_sha256
from spora.structural_journal import journal_path, load_journal


def validate_probes(parent, candidate, cases):
    for field in ('settings', 'profile_sha256', 'selector_sha256', 'device'):
        if not parent.get(field) or parent[field] != candidate.get(field):
            raise ValueError(f'Unmatched trial: {field}')
    expected = {(case['case_id'], probe['probe_id']): (case['payload'], probe)
                for case in cases for probe in case['payload']['probes']}
    if not expected or len(expected) != sum(len(c['payload']['probes']) for c in cases):
        raise ValueError('Missing or duplicate review probes')
    groups = {c['case_id']: (c['split'], c['independence_group_id']) for c in cases}
    by_arm = {}
    for name, arm in [('parent', parent), ('candidate', candidate)]:
        indexed = {(r['case_id'], r['probe_id']): r for r in arm['rows']}
        if arm['condition'] != name or len(indexed) != len(arm['rows']) or indexed.keys() != expected.keys():
            raise ValueError('Missing or duplicate observations')
        for key, (payload, probe) in expected.items():
            row = indexed[key]
            if (row['split'], row['independence_group_id']) != groups[key[0]]:
                raise ValueError('Probe group mismatch')
            if row['question'] != probe['question']:
                raise ValueError('Prompt mismatch')
            scores = score_probe(probe, row['result'], payload['entity_key'])
            if (row['expected_evidence'] != probe.get('expected_evidence')
                    or row['required_answer_fragments'] != probe.get('required_answer_fragments', [])
                    or any(row[field] != value for field, value in scores.items())):
                raise ValueError('Probe or score differs from frozen case')
        by_arm[name] = indexed
    return expected, by_arm


def make_pairs(parent, candidate, cases, events):
    expected, by_arm = validate_probes(parent, candidate, cases)
    return anonymize(expected, by_arm, events)


def anonymize(expected, by_arm, events):
    if len(by_arm) != 2 or not expected or any(rows.keys() != expected.keys() for rows in by_arm.values()):
        raise ValueError('Expected two complete review arms')
    rng = random.SystemRandom()
    pairs, mapping = [], {}
    for key, (payload, probe) in expected.items():
        arms = list(by_arm)
        rng.shuffle(arms)
        answers = {label: by_arm[arm][key]['result']['answer'] for label, arm in zip('AB', arms)}
        timeline = [e['identity_text'] + '：' + e['fact_text'] for e in events
                    if e['entity'] == payload['entity_key']]
        if not timeline:
            raise ValueError('Missing exposure history')
        ticket = f'{rng.getrandbits(96):024x}'
        mapping[ticket] = {'case': key, 'arms': dict(zip('AB', arms))}
        pairs.append({'ticket': ticket, 'timeline': timeline, 'question': probe['question'],
                      'answers': answers, 'review': {label: {
                          'answers_question': None, 'correct_time_and_entity': None,
                          'unsupported_claims': None, 'natural_expression': None,
                          'ambiguous_question': None, 'notes': None,
                      } for label in 'AB'}})
    rng.shuffle(pairs)
    return pairs, mapping


def validate_exposures(cases, additions):
    expected = [(case['payload'], item) for case in cases for item in case['payload']['exposures']]
    if not expected or len(expected) != len(additions):
        raise ValueError('Exposure count mismatch')
    for (payload, exposure), entry in zip(expected, additions, strict=True):
        event = entry['event']
        if (event['kind'] != 'structured_relation' or event['entity'] != payload['entity_key']
                or event['identity_text'] != payload['identity'] or any(event[k] != exposure[k] for k in
                    ('relation', 'fact_text', 'query_text', 'replace_existing', 'retain_previous'))):
            raise ValueError('Journal does not match frozen exposures')


def load_trial(trial, observation):
    cases = []
    for split, row in observation['cases'].items():
        artifact = Path(row['artifact']['path'])
        if file_sha256(artifact) != row['artifact']['sha256']:
            raise ValueError('Frozen cases changed')
        manifest = json.loads(artifact.read_text(encoding='utf-8'))
        if (manifest['split'] != split or manifest['source_sha256'] != observation['normalization']['case_source_sha256']
                or len(manifest['cases']) != row['count']):
            raise ValueError('Case source mismatch')
        cases.extend(manifest['cases'])
    binding = observation.get('answer_sha256')
    if binding is None:
        # The original v2 observation predates answer hashes; its blind export recorded both.
        binding = json.loads((trial / 'review/local_mapping.json').read_text(encoding='utf-8'))['inputs']
    profiles = {'parent': trial / 'parent.pt', 'candidate': trial / 'profile.pt'}
    inputs, runs, histories = {}, {}, {}
    for arm, profile in profiles.items():
        path = trial / f'{arm}-answers.json'
        inputs[arm] = file_sha256(path)
        run = runs[arm] = json.loads(path.read_text(encoding='utf-8'))
        history = load_journal(journal_path(profile), file_sha256(profile))
        components = {c['name']: c['sha256'] for c in observation[arm]['components']}
        if binding[arm] != inputs[arm] or file_sha256(path) != inputs[arm]:
            raise ValueError('Changed trial answers')
        if (run['journal_enabled'] is not True or run['profile_sha256'] != observation[arm]['sha256']
                or run['profile_sha256'] != file_sha256(profile) or run['journal_sha256'] != history['digest']
                or components['structural_journal'] != history['digest']
                or components['structural_selector'] != run['selector_sha256']):
            raise ValueError('Profile and response binding mismatch')
        histories[arm] = history['events']
    prefix = histories['parent']
    if not prefix or len(histories['candidate']) <= len(prefix) or histories['candidate'][:len(prefix)] != prefix:
        raise ValueError('Parent history diverged')
    validate_exposures(cases, histories['candidate'][len(prefix):])
    return runs, cases, histories, inputs


def export(trial, output):
    observation = json.loads((trial / 'observation.json').read_text(encoding='utf-8'))
    if file_sha256(trial / 'observation.json') != json.loads(
            (trial / 'evaluation.json').read_text(encoding='utf-8'))['observation']['sha256']:
        raise ValueError('Changed trial observation')
    runs, cases, histories, inputs = load_trial(trial, observation)
    pairs, mapping = make_pairs(runs['parent'], runs['candidate'], cases,
                                [item['event'] for item in histories['candidate']])
    write_review(output, inputs, pairs, mapping)


def write_review(output, inputs, pairs, mapping):
    output.mkdir(exist_ok=False)
    queue = {'scope': '按更新后的事实核对回答。记录由早到晚，同类新值替代旧值。允许自然改写；标出无依据的补充、问题歧义与答非所问。',
             'pairs': pairs}
    blind = output / 'blind.json'
    blind.write_text(json.dumps(queue, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (output / 'local_mapping.json').write_text(json.dumps({
        'inputs': inputs, 'blind_sha256': file_sha256(blind), 'mapping': mapping,
    }, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(len(pairs), 'pairs, unreviewed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    export(args.trial, args.output)
