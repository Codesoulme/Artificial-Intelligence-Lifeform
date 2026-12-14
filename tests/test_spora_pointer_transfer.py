import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from scripts import audit_spora_pointer_transfer as trial


class PointerTransferTests(unittest.TestCase):
    def setUp(self):
        self.data = trial.read(trial.DATA)
        self.rows = trial.matrix(self.data)

    def test_frozen_matrix(self):
        self.assertEqual(trial.file_sha256(trial.DATA), trial.PINS[trial.DATA])
        self.assertEqual(sum('reason' in r for r in self.rows), 24)
        self.assertEqual(sum('single' in r for r in self.rows), 4)
        self.assertEqual(sum(r['versions'][0] > r['versions'][1] for r in self.rows if 'values' in r), 12)

    def test_joined_and_foreign_are_distinct_from_in_order(self):
        probe = self.rows[0]
        a, b = probe['values']
        people = self.data['people']
        joined = trial.score(probe, a + '住在' + b, people)
        self.assertTrue(joined['ordered_once'] and joined['joined'])
        foreign = trial.score(probe, a + ',' + b + ',' + people[1][3][2], people)
        self.assertTrue(foreign['foreign'])
        self.assertFalse(foreign['ordered_once'] or foreign['joined'])
        self.assertFalse(trial.score(probe, b + ',' + a, people)['ordered_once'])

    def test_single_checks_identity_and_version(self):
        probe = self.rows[-1]
        evidence = {'kind': 'structured_memory_answer', 'identity_text': probe['name'], 'key': probe['key'],
                    'fact_text': '职业是' + probe['single'], 'relation_label': 'occupation', 'local_version': 2}
        self.assertTrue(trial.selection(probe, evidence, []))
        for key, value in [('key', 0), ('local_version', 1), ('identity_text', 'other')]:
            self.assertFalse(trial.selection(probe, {**evidence, key: value}, []))

    def test_fallback_calls_real_route_and_observes_tail(self):
        base = SimpleNamespace(generate=Mock(return_value=torch.tensor([[1, 2, 9]])))
        chat = Mock(base=base, tokenizer=SimpleNamespace(eos_token_id=9))

        def respond(question, **settings):
            self.assertFalse(settings['record_experience'] or settings['structural_evidence_copy'])
            base.generate(input_ids=torch.tensor([[1, 2]]))
            return {'record_experience': False, 'structural_miss': None, 'structural_evidence': None, 'answer': ''}

        chat.free_answer_with_structured_memory.side_effect = respond
        with patch.object(trial.reader, 'answer', return_value={'route': 'unchanged', 'evidence': None}):
            a = trial.generate(chat, None, 'q', 'native')
            b = trial.generate(chat, None, 'q', 'pointer')
        self.assertEqual(base.generate.call_count, 2)
        self.assertEqual(a['result'], b['result'])
        self.assertEqual(b['result'], {'answer': '', 'token_ids': [9], 'ended': True})
        self.assertEqual(b['route'], 'fallback')
