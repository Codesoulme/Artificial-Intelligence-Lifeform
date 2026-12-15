import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from spora.growth_audit import GrowthSource, write_growth_manifest
from spora.growth_evaluation import (
    CASE_SPLIT_FORMAT,
    artifact_bundle_sha256,
    build_growth_evaluation,
    file_sha256,
    growth_case_digest,
    write_growth_evaluation,
)


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'configs/spora-growth-evaluation-v2.json'


def sha(value):
    return hashlib.sha256(value).hexdigest()


def page(controls):
    buttons = [
        {'id': intent, 'type': 'button', 'props': {'label': label}, 'actions': [{
            'id': 'do-' + intent, 'kind': 'submit', 'label': label, 'payload': {'intent': intent},
        }]}
        for intent, label in controls.items()
    ]
    spec = {'format': 'spora-generative-ui-v1',
            'root': {'id': 'root', 'type': 'row', 'children': buttons}}
    return '```spora-ui\n' + json.dumps(spec) + '\n```'


def write_ui(root, observation, mutate=None):
    candidate = observation['candidate']
    replay = {
        'format': 'spora-native-ui-replay-v1',
        'candidate_bundle_sha256': artifact_bundle_sha256(
            candidate['sha256'], candidate.get('components', [])),
        'case_digests': {name: observation['cases'][name]['case_digest']
                         for name in ('heldout_new', 'recovery')},
        'results': {},
    }
    for name in replay['case_digests']:
        manifest = json.loads(Path(observation['cases'][name]['artifact']['path']).read_bytes())
        for case in manifest['cases']:
            task = case['payload'].get('native_ui')
            if not task:
                continue
            row = {'source': 'model', 'host_completed': False, 'initial': 'No controls needed.'}
            replay['results'][case['case_id']] = row
            if task == 'text':
                continue
            controls = task['buttons']
            remaining = dict(controls)
            del remaining[task['click']]
            row.update(initial=page(controls), node=task['click'], action='do-' + task['click'])
            for key, applied, buttons in [('changed', True, remaining), ('unchanged', False, controls)]:
                row[key] = dict(applied=applied, intent=task['click'], output=page(buttons))
                if name == 'recovery':
                    row[key]['restored'] = page(buttons)
    if mutate:
        mutate(replay)
    path = root / 'ui.json'
    path.write_text(json.dumps(replay), encoding='utf-8')
    observation['native_ui'] = {'path': str(path), 'sha256': file_sha256(path)}


class GrowthEvaluationTests(unittest.TestCase):
    def make_fixture(self, root, *, presentation=None):
        source = root / 'values.jsonl'
        source.write_text(
            json.dumps({
                'kind': 'value_experience',
                'id': 'experience-1',
                'observed_at': '2026-12-14T00:00:00+00:00',
            }) + '\n',
            encoding='utf-8',
        )
        audit = root / 'growth-audit.json'
        write_growth_manifest(
            audit,
            [GrowthSource('value', 'value_experience', source)],
        )
        parent = root / 'parent.pt'
        candidate = root / 'candidate.pt'
        parent.write_bytes(b'parent')
        candidate.write_bytes(b'candidate')
        cases = {}
        roles = {
            'development': 'selection',
            'heldout_new': 'new_capability',
            'heldout_regression': 'old_capability',
            'recovery': 'recovery',
        }
        for name in ('development', 'heldout_new', 'heldout_regression', 'recovery'):
            artifact = root / f'{name}.json'
            rows = [
                {
                    'case_id': f'{name}-case-{index}',
                    'independence_group_id': f'{name}-group-{index}',
                    'payload': {'input': f'{name} input {index}', 'expected': 'pass'},
                }
                for index in (1, 2)
            ]
            if name == 'heldout_new':
                rows[0]['payload']['native_ui'] = 'text'
                rows[1]['payload']['native_ui'] = {
                    'buttons': {'sort': 'Sort', 'filter': 'Filter'}, 'click': 'sort'}
            if name == 'recovery':
                rows[0]['payload']['native_ui'] = {
                    'buttons': {'add': 'Add', 'remove': 'Remove'}, 'click': 'remove'}
                if presentation is not None:
                    rows[0]['payload']['native_ui']['presentation'] = presentation
            artifact.write_text(json.dumps({
                'format': CASE_SPLIT_FORMAT,
                'split': name,
                'role': roles[name],
                'sealed': name != 'development',
                'cases': rows,
            }, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
            cases[name] = {
                'count': len(rows),
                'case_digest': growth_case_digest(rows),
                'artifact': {
                    'path': str(artifact),
                    'sha256': file_sha256(artifact),
                },
            }
        observation = {
            'source_audit_sha256': file_sha256(audit),
            'parent': {'path': str(parent), 'sha256': file_sha256(parent)},
            'candidate': {'path': str(candidate), 'sha256': file_sha256(candidate)},
            'cases': cases,
            'dimensions': {
                'new_capability': {
                    'baseline': 0.20,
                    'candidate': 0.30,
                    'evidence': ['heldout-new-result.json'],
                },
                'old_capability': {
                    'baseline': 0.80,
                    'candidate': 0.80,
                    'evidence': ['heldout-regression-result.json'],
                },
                'temporal_continuity': {
                    'passed': True,
                    'evidence': ['temporal-result.json'],
                },
                'natural_generation': {
                    'passed': True,
                    'evidence_quality': 'independent_review',
                    'evidence': ['natural-review.json'],
                },
                'recovery': {
                    'passed': True,
                    'evidence_quality': 'runtime_replay',
                    'evidence': ['recovery-result.json'],
                },
                'cost': {
                    'latency_p95_ms': 1000,
                    'peak_gpu_bytes': 1024,
                    'disk_growth_bytes': 1024,
                    'evidence': ['cost-result.json'],
                },
                'rollback': {
                    'passed': True,
                    'evidence_quality': 'exact_artifact',
                    'evidence': ['rollback-result.json'],
                },
            },
        }
        write_ui(root, observation)
        observation_path = root / 'observation.json'
        observation_path.write_text(
            json.dumps(observation, ensure_ascii=False, indent=2) + '\n',
            encoding='utf-8',
        )
        return audit, observation_path, observation

    def rewrite_case_manifest(self, observation, split, *, update_case_digest=True):
        row = observation['cases'][split]
        artifact = Path(row['artifact']['path'])
        manifest = json.loads(artifact.read_text(encoding='utf-8'))
        artifact.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + '\n',
            encoding='utf-8',
        )
        row['artifact']['sha256'] = file_sha256(artifact)
        if update_case_digest:
            row['case_digest'] = growth_case_digest(manifest['cases'])
        return manifest

    def test_all_dimensions_and_bindings_are_required_for_publication(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            audit, observation, _ = self.make_fixture(root)
            result = build_growth_evaluation(PROTOCOL, observation, audit)
            self.assertTrue(result['publish_ready'])
            self.assertEqual(result['native_ui']['counts'], dict(text=1, paired=1, recovery=1))
            self.assertEqual(result['status'], 'publish_ready')
            output = root / 'evaluation.json'
            written = write_growth_evaluation(output, PROTOCOL, observation, audit)
            self.assertEqual(written['binding']['source_audit']['status'], 'verified')
            self.assertEqual(json.loads(output.read_text())['status'], 'publish_ready')

    def test_seven_dimensions_alone_do_not_pass(self):
        with TemporaryDirectory() as directory:
            audit, path, observation = self.make_fixture(Path(directory))
            observation.pop('native_ui')
            path.write_text(json.dumps(observation), encoding='utf-8')
            result = build_growth_evaluation(PROTOCOL, path, audit)
            self.assertFalse(result['publish_ready'])
            self.assertEqual(result['reasons'], ['native_ui:replay_missing'])

    def test_ui_replay_cannot_substitute_controls_source_or_cases(self):
        pair = 'heldout_new-case-2'
        for name, mutate in {
            'template': lambda r: r['results'][pair].update(source='host'),
            'completed': lambda r: r['results'][pair].update(host_completed=True),
            'not_text': lambda r: r['results']['heldout_new-case-1'].update(initial=r['results'][pair]['initial']),
            'missing': lambda r: r['results'][pair].pop('unchanged'),
            'no_change': lambda r: r['results'][pair]['changed'].update(output=r['results'][pair]['initial']),
            'wrong_click': lambda r: r['results'][pair].update(node='filter', action='do-filter'),
            'mislabeled': lambda r: r['results'][pair]['changed'].update(output=page({'filter': 'Sort'})),
            'wrong_outcome': lambda r: r['results'][pair]['unchanged'].update(applied=0),
            'invalid_ui': lambda r: r['results'][pair].update(initial='```spora-ui\nbroken\n```'),
            'wrong_split': lambda r: r['case_digests'].update(recovery='0' * 64),
            'extra': lambda r: r['results'].update(extra={}),
            'incomplete': lambda r: r['results'].pop('recovery-case-1'),
            'changed_after_restart': lambda r: r['results']['recovery-case-1']['changed'].update(
                restored=page({'add': 'Add'}).replace('root', 'another')),
        }.items():
            with self.subTest(name=name), TemporaryDirectory() as directory:
                root = Path(directory)
                audit, path, observation = self.make_fixture(root)
                write_ui(root, observation, mutate)
                path.write_text(json.dumps(observation), encoding='utf-8')
                result = build_growth_evaluation(PROTOCOL, path, audit)
                self.assertFalse(result['publish_ready'])
                self.assertEqual(result['reasons'], ['native_ui:invalid_replay'])

    def test_sealed_presentation_checks_both_outcomes_and_restored_prose(self):
        task = dict(mode='mixed', layout='col', order=['remove', 'add'])

        def capture(replay):
            row = replay['results']['recovery-case-1']
            controls = {'remove': 'Remove', 'add': 'Add'}
            row['initial'] = 'Select an operation.\n' + page(controls).replace('"row"', '"col"')
            for name, buttons in [('changed', {'add': 'Add'}), ('unchanged', controls)]:
                output = 'Available actions.\n' + page(buttons).replace('"row"', '"col"')
                row[name].update(output=output, restored=output)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            audit, path, observation = self.make_fixture(root, presentation=task)
            for fault in (None, 'no_text', 'layout', 'order', 'restored'):
                def mutate(replay):
                    capture(replay)
                    row = replay['results']['recovery-case-1']
                    if fault == 'no_text':
                        row['changed']['output'] = row['changed']['restored'] = (
                            page({'add': 'Add'}).replace('"row"', '"col"'))
                    elif fault == 'layout':
                        row['initial'] = row['initial'].replace('"col"', '"row"')
                    elif fault == 'order':
                        reversed_page = page({'add': 'Add', 'remove': 'Remove'})
                        row['unchanged']['output'] = row['unchanged']['restored'] = (
                            'Available actions.\n' + reversed_page.replace('"row"', '"col"'))
                    elif fault == 'restored':
                        row['changed']['restored'] = 'Edited ' + row['changed']['output']

                with self.subTest(fault=fault):
                    write_ui(root, observation, mutate)
                    path.write_text(json.dumps(observation), encoding='utf-8')
                    result = build_growth_evaluation(PROTOCOL, path, audit)
                    self.assertEqual(result['publish_ready'], fault is None)
                    if fault:
                        self.assertEqual(result['reasons'], ['native_ui:invalid_replay'])

    def test_ui_only_task_requires_exact_presentation_and_no_prose(self):
        task = dict(mode='ui', layout='row', order=['add', 'remove'])
        for change in ({}, dict(order=['add', 'add']), dict(layout='grid'), dict(mode='other')):
            with self.subTest(change=change), TemporaryDirectory() as directory:
                root = Path(directory)
                audit, path, observation = self.make_fixture(root, presentation={**task, **change})
                self.assertEqual(build_growth_evaluation(PROTOCOL, path, audit)['publish_ready'], not change)
                if not change:
                    def extra_text(replay):
                        replay['results']['recovery-case-1']['initial'] = (
                            'Extra text\n' + page({'add': 'Add', 'remove': 'Remove'}))
                    write_ui(root, observation, extra_text)
                    path.write_text(json.dumps(observation), encoding='utf-8')
                    result = build_growth_evaluation(PROTOCOL, path, audit)
                    self.assertEqual(result['reasons'], ['native_ui:invalid_replay'])

    def test_ui_file_digest_and_policy_are_required(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            audit, path, _ = self.make_fixture(root)
            protocol = json.loads(PROTOCOL.read_bytes())
            protocol['publication'].pop('requires_native_ui_replay')
            old = root / 'old.json'
            old.write_text(json.dumps(protocol), encoding='utf-8')
            result = build_growth_evaluation(old, path, audit)
            self.assertEqual(result['reasons'], ['native_ui:policy_missing'])
            (root / 'ui.json').write_bytes(b'{}')
            result = build_growth_evaluation(PROTOCOL, path, audit)
            self.assertEqual(result['reasons'], ['native_ui:artifact_digest_mismatch'])

    def test_missing_recovery_and_duplicate_heldout_cases_block_publication(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            audit, observation_path, observation = self.make_fixture(root)
            observation.pop('dimensions')['recovery'] = None
            observation['cases']['recovery']['case_digest'] = observation['cases']['heldout_new']['case_digest']
            observation_path.write_text(json.dumps(observation), encoding='utf-8')
            result = build_growth_evaluation(PROTOCOL, observation_path, audit)
            self.assertFalse(result['publish_ready'])
            self.assertIn('case_binding_incomplete', result['reasons'])
            self.assertTrue(any('recovery:' in reason for reason in result['reasons']))

    def test_changed_candidate_is_rejected_even_when_metrics_pass(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            audit, observation_path, _ = self.make_fixture(root)
            candidate = root / 'candidate.pt'
            candidate.write_bytes(b'changed')
            result = build_growth_evaluation(PROTOCOL, observation_path, audit)
            self.assertFalse(result['publish_ready'])
            self.assertEqual(result['binding']['candidate']['reason'], 'artifact_digest_mismatch')
            self.assertIn('candidate_unverified', result['reasons'])

    def test_copied_parent_bytes_do_not_count_as_a_distinct_candidate(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            audit, observation_path, observation = self.make_fixture(root)
            candidate = root / 'candidate.pt'
            candidate.write_bytes((root / 'parent.pt').read_bytes())
            observation['candidate']['sha256'] = file_sha256(candidate)
            observation_path.write_text(json.dumps(observation), encoding='utf-8')
            result = build_growth_evaluation(PROTOCOL, observation_path, audit)
            self.assertFalse(result['binding']['candidate_parent_distinct'])
            self.assertFalse(result['publish_ready'])
            self.assertIn('candidate_parent_not_distinct', result['reasons'])

    def test_bound_journal_distinguishes_same_weight_memory_candidate(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            audit, observation_path, observation = self.make_fixture(root)
            candidate = root / 'candidate.pt'
            candidate.write_bytes((root / 'parent.pt').read_bytes())
            observation['candidate']['sha256'] = file_sha256(candidate)
            selector = root / 'selector.pt'
            journal = root / 'candidate.journal.jsonl'
            selector.write_bytes(b'shared selector')
            journal.write_bytes(b'append-only candidate state')
            component = lambda name, path: {
                'name': name,
                'path': str(path),
                'sha256': file_sha256(path),
            }
            observation['candidate']['components'] = [
                component('selector', selector),
                component('journal', journal),
            ]
            observation['parent']['components'] = [
                component('selector', selector),
            ]
            observation_path.write_text(json.dumps(observation), encoding='utf-8')
            result = build_growth_evaluation(PROTOCOL, observation_path, audit)
            self.assertTrue(result['binding']['candidate_parent_distinct'])
            self.assertEqual(result['binding']['candidate']['status'], 'verified')
            self.assertEqual(result['reasons'], ['native_ui:invalid_replay'])
            write_ui(root, observation)
            observation_path.write_text(json.dumps(observation), encoding='utf-8')
            result = build_growth_evaluation(PROTOCOL, observation_path, audit)
            self.assertTrue(result['publish_ready'])

    def test_changed_candidate_component_is_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            audit, observation_path, observation = self.make_fixture(root)
            component = root / 'journal.jsonl'
            component.write_bytes(b'original state')
            observation['candidate']['components'] = [{
                'name': 'journal',
                'path': str(component),
                'sha256': file_sha256(component),
            }]
            observation_path.write_text(json.dumps(observation), encoding='utf-8')
            component.write_bytes(b'tampered state')
            result = build_growth_evaluation(PROTOCOL, observation_path, audit)
            self.assertFalse(result['publish_ready'])
            self.assertEqual(result['binding']['candidate']['status'], 'rejected')
            self.assertIn(
                'artifact_component_digest_mismatch',
                result['binding']['candidate']['reasons'],
            )

    def test_case_id_overlap_blocks_publication_even_with_distinct_digests(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            audit, observation_path, observation = self.make_fixture(root)
            heldout = json.loads(
                Path(observation['cases']['heldout_new']['artifact']['path'])
                .read_text(encoding='utf-8')
            )
            regression = json.loads(
                Path(observation['cases']['heldout_regression']['artifact']['path'])
                .read_text(encoding='utf-8')
            )
            regression['cases'][0]['case_id'] = heldout['cases'][0]['case_id']
            regression_path = Path(
                observation['cases']['heldout_regression']['artifact']['path']
            )
            regression_path.write_text(
                json.dumps(regression, ensure_ascii=False, indent=2) + '\n',
                encoding='utf-8',
            )
            regression_row = observation['cases']['heldout_regression']
            regression_row['artifact']['sha256'] = file_sha256(regression_path)
            regression_row['case_digest'] = growth_case_digest(regression['cases'])
            observation_path.write_text(json.dumps(observation), encoding='utf-8')

            result = build_growth_evaluation(PROTOCOL, observation_path, audit)

            self.assertFalse(result['publish_ready'])
            self.assertIn(
                'heldout_regression:case_id_overlap', result['cases']['reason']
            )

    def test_independence_group_overlap_blocks_publication(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            audit, observation_path, observation = self.make_fixture(root)
            heldout = json.loads(
                Path(observation['cases']['heldout_new']['artifact']['path'])
                .read_text(encoding='utf-8')
            )
            regression = json.loads(
                Path(observation['cases']['heldout_regression']['artifact']['path'])
                .read_text(encoding='utf-8')
            )
            regression['cases'][0]['independence_group_id'] = (
                heldout['cases'][0]['independence_group_id']
            )
            path = Path(observation['cases']['heldout_regression']['artifact']['path'])
            path.write_text(
                json.dumps(regression, ensure_ascii=False, indent=2) + '\n',
                encoding='utf-8',
            )
            observation['cases']['heldout_regression']['artifact']['sha256'] = file_sha256(path)
            observation['cases']['heldout_regression']['case_digest'] = growth_case_digest(
                regression['cases']
            )
            observation_path.write_text(json.dumps(observation), encoding='utf-8')

            result = build_growth_evaluation(PROTOCOL, observation_path, audit)

            self.assertFalse(result['publish_ready'])
            self.assertIn(
                'heldout_regression:independence_group_overlap',
                result['cases']['reason'],
            )

    def test_identical_case_payloads_cannot_hide_behind_new_ids(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            audit, observation_path, observation = self.make_fixture(root)
            heldout = json.loads(
                Path(observation['cases']['heldout_new']['artifact']['path'])
                .read_text(encoding='utf-8')
            )
            regression_path = Path(
                observation['cases']['heldout_regression']['artifact']['path']
            )
            regression = json.loads(regression_path.read_text(encoding='utf-8'))
            regression['cases'][0]['payload'] = heldout['cases'][0]['payload']
            regression_path.write_text(
                json.dumps(regression, ensure_ascii=False, indent=2) + '\n',
                encoding='utf-8',
            )
            observation['cases']['heldout_regression']['artifact']['sha256'] = (
                file_sha256(regression_path)
            )
            observation['cases']['heldout_regression']['case_digest'] = (
                growth_case_digest(regression['cases'])
            )
            observation_path.write_text(json.dumps(observation), encoding='utf-8')

            result = build_growth_evaluation(PROTOCOL, observation_path, audit)

            self.assertFalse(result['publish_ready'])
            self.assertIn(
                'heldout_regression:case_payload_overlap', result['cases']['reason']
            )

    def test_case_digest_is_recomputed_from_manifest_payload(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            audit, observation_path, observation = self.make_fixture(root)
            manifest = self.rewrite_case_manifest(
                observation, 'heldout_new', update_case_digest=False
            )
            manifest['cases'][0]['payload']['expected'] = 'changed'
            path = Path(observation['cases']['heldout_new']['artifact']['path'])
            path.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2) + '\n',
                encoding='utf-8',
            )
            observation['cases']['heldout_new']['artifact']['sha256'] = file_sha256(path)
            observation_path.write_text(json.dumps(observation), encoding='utf-8')

            result = build_growth_evaluation(PROTOCOL, observation_path, audit)

            self.assertFalse(result['publish_ready'])
            self.assertIn(
                'heldout_new:case_digest_mismatch', result['cases']['reason']
            )

    def test_noncanonical_case_payload_is_rejected_without_crashing(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            audit, observation_path, observation = self.make_fixture(root)
            manifest = json.loads(
                Path(observation['cases']['heldout_new']['artifact']['path'])
                .read_text(encoding='utf-8')
            )
            manifest['cases'][0]['payload']['unexpected'] = float('nan')
            path = Path(observation['cases']['heldout_new']['artifact']['path'])
            path.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2) + '\n',
                encoding='utf-8',
            )
            observation['cases']['heldout_new']['artifact']['sha256'] = file_sha256(path)
            observation_path.write_text(json.dumps(observation), encoding='utf-8')

            result = build_growth_evaluation(PROTOCOL, observation_path, audit)

            self.assertFalse(result['publish_ready'])
            self.assertIn(
                'heldout_new:case_content_not_canonical', result['cases']['reason']
            )


if __name__ == '__main__':
    unittest.main()
