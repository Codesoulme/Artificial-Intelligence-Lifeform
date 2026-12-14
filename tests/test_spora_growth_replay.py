from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from scripts.diagnose_spora_growth_reader import name_intervention, oracle_record
from scripts.prepare_spora_growth_blind import load_trial, make_pairs, validate_exposures, validate_probes
from scripts.replay_spora_growth_rollback import compare, restore_copy
from scripts.run_spora_growth_structural_case_suite import probe_breakdown, score_probe
from spora.structural_journal import append_event, ensure_journal, file_sha256, journal_path


class GrowthReplayTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.parent = self.root / 'parent.pt'
        self.candidate = self.root / 'profile.pt'
        self.target = self.root / 'rollback/isolated.pt'
        self.probe = {'probe_id': 'p', 'question': 'unknown?', 'expected_evidence': None}
        group = {'case_id': 'c', 'split': 'development', 'independence_group_id': 'group'}
        self.events = [{'entity': 4, 'relation': 'occupation', 'identity_text': 'Lee', 'fact_text': name,
                        'kind': 'structured_relation', 'revision_after': i, 'query_text': 'job?',
                        'minimum_write_strength': 0.2, 'replace_existing': i > 1, 'retain_previous': i > 1,
                        'identity_length': 1, 'fact_length': 1} for i, name in enumerate(['one', 'two'], 1)]
        self.cases = [{**group, 'payload': {'entity_key': 4, 'identity': 'Lee', 'probes': [self.probe],
                                            'exposures': [self.events[1]]}}]
        manifest = self.root / 'cases.json'
        manifest.write_text(json.dumps({'cases': self.cases, 'split': 'development', 'source_sha256': 'source'}),
                            encoding='utf-8')
        self.observation = {'cases': {'development': {'count': 1, 'artifact': {
            'path': str(manifest), 'sha256': file_sha256(manifest)}}}, 'answer_sha256': {},
            'normalization': {'case_source_sha256': 'source'}}
        self.runs = {}
        for arm, path, events in [('parent', self.parent, self.events[:1]),
                                  ('candidate', self.candidate, self.events)]:
            path.write_bytes(b'profile')
            digest = file_sha256(path)
            journal = ensure_journal(path, digest)
            for event in events:
                append_event(journal, expected_digest=file_sha256(journal), base_checkpoint_sha256=digest, event=event)
            self.observation[arm] = {'sha256': digest, 'components': [
                {'name': 'structural_journal', 'sha256': file_sha256(journal)},
                {'name': 'structural_selector', 'sha256': 'selector'}]}
            result = {'answer': arm}
            row = {**self.probe, **group, 'required_answer_fragments': [], 'result': result,
                   **score_probe(self.probe, result)}
            run = self.runs[arm] = {'profile_sha256': digest, 'selector_sha256': 'selector',
                'journal_sha256': file_sha256(journal), 'settings': {'sample': False}, 'device': 'cpu',
                'condition': arm, 'rows': [row], 'journal_enabled': True,
                'revision_checks': [{'revision': e['revision_after'], 'passed': True} for e in events]}
            answers = self.root / f'{arm}-answers.json'
            answers.write_text(json.dumps(run), encoding='utf-8')
            self.observation['answer_sha256'][arm] = file_sha256(answers)

    def test_restore_preserves_originals_and_refuses_overwrite(self):
        original = file_sha256(journal_path(self.candidate))
        report = restore_copy(self.candidate, self.parent, self.target)
        self.assertEqual((report['removed_events'], report['remaining_events']), (1, 1))
        self.assertEqual(file_sha256(journal_path(self.target)), file_sha256(journal_path(self.parent)))
        self.assertEqual(original, file_sha256(journal_path(self.candidate)))
        with self.assertRaises(FileExistsError):
            restore_copy(self.candidate, self.parent, self.target)

    def test_divergent_parent_rejected_before_copy(self):
        other = self.root / 'other.pt'
        other.write_bytes(self.parent.read_bytes())
        path = ensure_journal(other, file_sha256(other))
        append_event(path, expected_digest=file_sha256(path), base_checkpoint_sha256=file_sha256(other),
                     event={**self.events[0], 'fact_text': 'different'})
        with self.assertRaisesRegex(ValueError, 'prefix'):
            restore_copy(self.candidate, other, self.target)
        self.assertFalse(self.target.parent.exists())

    def test_full_result_comparison_detects_evidence_change(self):
        parent = self.runs['parent']
        restored = deepcopy(parent)
        restored['rows'][0]['latency_ms'] = 15
        self.assertEqual(compare(parent, restored), [])
        restored['rows'][0]['result']['structural_evidence'] = {'revision': 9}
        self.assertEqual(compare(parent, restored), ['c:p'])
        restored['rows'].clear()
        with self.assertRaises(ValueError):
            compare(parent, restored)

    def test_review_rejects_missing_question_wrong_prompt_or_score(self):
        for change in [[], [{'question': 'different?'}], [{'passed': False}], [{}, {}]]:
            candidate = deepcopy(self.runs['candidate'])
            candidate['rows'] = [{**candidate['rows'][0], **row} for row in change]
            with self.assertRaises(ValueError):
                validate_probes(self.runs['parent'], candidate, self.cases)

    def test_blinding_keeps_ordered_history_and_separate_mapping(self):
        pairs, mapping = make_pairs(self.runs['parent'], self.runs['candidate'], self.cases, self.events)
        pair = pairs[0]
        self.assertNotIn('arms', pair)
        self.assertEqual(pair['answers'], mapping[pair['ticket']]['arms'])
        self.assertEqual(pair['timeline'], ['Lee：one', 'Lee：two'])
        self.assertIsNone(pair['review']['A']['natural_expression'])
        breakdown = probe_breakdown(self.runs['parent']['rows'])
        self.assertEqual(breakdown['positive_probes'], 0)
        self.assertFalse(breakdown['negative_answer_semantics_scored'])

    def test_trial_rejects_changed_response_and_mismatched_component(self):
        load_trial(self.root, self.observation)
        altered = deepcopy(self.observation)
        altered['parent']['components'][0]['sha256'] = 'wrong'
        with self.assertRaisesRegex(ValueError, 'binding'):
            load_trial(self.root, altered)
        self.runs['parent']['rows'][0]['result']['answer'] = 'edited'
        (self.root / 'parent-answers.json').write_text(json.dumps(self.runs['parent']), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Changed trial answers'):
            load_trial(self.root, self.observation)

    def test_frozen_history_rejects_substituted_exposure(self):
        with self.assertRaisesRegex(ValueError, 'frozen exposures'):
            validate_exposures(self.cases, [{'event': self.events[0]}])

    def test_name_intervention_changes_only_named_inputs_and_copy_flag(self):
        chat = Mock()
        chat.free_answer.return_value = {'answer': 'one'}
        evidence = {'identity_text': 'Lee', 'answer': 'one', 'revision': 5, 'relation_temporal': 'past'}
        probe = {'question': 'Lee job?', 'required_answer_fragments': ['one']}
        rows = name_intervention(chat, probe, evidence, ['Lee', 'Kim'])
        self.assertEqual([(v['synthetic_swap'], v['copy']) for v in rows],
                         [(False, True), (False, False), (True, True), (True, False)])
        self.assertEqual(chat.free_history.clear.call_count, 4)
        for call, variant in zip(chat.free_answer.call_args_list, rows, strict=True):
            self.assertEqual(call.args, (variant['identity'] + ' job?',))
            self.assertEqual(call.kwargs['structural_evidence'], {**evidence, 'identity_text': variant['identity']})
            self.assertFalse(call.kwargs['record_experience'])
        self.assertEqual(evidence['identity_text'], 'Lee')

    def test_oracle_requires_unique_event_and_actual_decoded_record(self):
        payload = {'entity_key': 4, 'identity': 'Lee'}
        probe = {'expected_evidence': {'relation': 'occupation', 'fact_text': 'one', 'temporal': 'past'}}
        chat = Mock()
        record = chat.read_structured_relation.return_value = {'revision': 1, 'slot': 0,
                                                               'identity_text': 'Lee', 'fact_text': 'one'}
        self.assertEqual(oracle_record(chat, self.events, payload, probe)['answer'], 'one')
        with self.assertRaisesRegex(ValueError, 'unique'):
            oracle_record(chat, self.events * 2, payload, probe)
        record['fact_text'] = 'wrong'
        with self.assertRaisesRegex(ValueError, 'round-trip'):
            oracle_record(chat, self.events, payload, probe)
