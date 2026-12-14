import unittest
from scripts.deepseek_spora_interleaved_natural_transaction import (make_cases, score_observation,
                                                                    answer_fingerprint, PEOPLE)
from scripts.deepseek_named_binding_probe import KEYS


class NaturalTransactionDesignTests(unittest.TestCase):
    def test_cases_have_four_initials_negatives_and_four_corrections(self):
        cases = make_cases()
        self.assertEqual([case['kind'] for case in cases],
                         ['initial'] * 4 + ['negative'] * 5 + ['correction'] * 4)
        self.assertEqual([case['index'] for case in cases[:4]], list(PEOPLE))
        self.assertEqual([case['index'] for case in cases[-4:]], list(PEOPLE))

    def test_correct_write_requires_actual_subject_value_and_committed_decision(self):
        case = {'index': PEOPLE[0], 'value': '茶'}
        correct = {'address_ok': True, 'predicted_address': [KEYS[PEOPLE[0]]] * 2,
                   'value': '茶', 'result': {'current_write': True}}
        self.assertTrue(score_observation(case, correct)['correct_current_write'])
        self.assertFalse(score_observation(case, {**correct, 'value': '咖啡'})['correct_current_write'])
        self.assertFalse(score_observation(case, {**correct, 'predicted_address': [1, 1]})['correct_current_write'])
        self.assertFalse(score_observation(case, {**correct, 'result': {'current_write': False}})['correct_current_write'])
        self.assertTrue(score_observation({'index': None}, correct)['false_current_write'])

    def test_negative_repeat_and_internal_defer_can_record_history(self):
        for action in ('repeat', 'defer'):
            observed = {'action': action, 'result': {'action': action, 'current_write': False,
                                                     'history_time': 7}}
            score = score_observation({'index': None}, observed)
            self.assertFalse(score['false_current_write'])
            self.assertTrue(score['false_history_recorded'])
        rejected = {'action': 'defer', 'result': {'action': 'defer', 'reason': 'candidate_guard'}}
        self.assertFalse(score_observation({'index': None}, rejected)['false_history_recorded'])

    def test_positive_wrong_subject_or_value_can_contaminate_history(self):
        case = {'index': PEOPLE[0], 'value': '茶'}
        event = {'address_ok': True, 'predicted_address': [KEYS[PEOPLE[0]]] * 2,
                 'value': '茶', 'result': {'current_write': True, 'history_time': 7}}
        self.assertFalse(score_observation(case, event)['incorrect_or_unverified_history_recorded'])
        for changed in ({'predicted_address': [KEYS[PEOPLE[1]]] * 2}, {'value': '咖啡'},
                        {'address_ok': False}):
            score = score_observation(case, {**event, **changed})
            self.assertTrue(score['incorrect_or_unverified_current_write'])
            self.assertTrue(score['incorrect_or_unverified_history_recorded'])
        repeat = {**event, 'value': '咖啡', 'result': {'current_write': False, 'history_time': 8}}
        score = score_observation(case, repeat)
        self.assertFalse(score['incorrect_or_unverified_current_write'])
        self.assertTrue(score['incorrect_or_unverified_history_recorded'])

    def test_reload_fingerprint_includes_historical_event_selection(self):
        row = {'result': {'accepted': True, 'reason': 'routed', 'key': 6, 'temporal_intent': 1,
                          'memory_event_selection': {'event_time': 3}, 'answer': '茶'}}
        changed = {'result': {**row['result'], 'memory_event_selection': {'event_time': 4}}}
        self.assertNotEqual(answer_fingerprint(row), answer_fingerprint(changed))


if __name__ == '__main__':
    unittest.main()
