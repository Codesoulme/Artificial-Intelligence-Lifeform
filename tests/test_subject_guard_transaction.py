import unittest

from scripts.deepseek_spora_subject_guard_transaction import apply_type_veto


class SubjectGuardTransactionTests(unittest.TestCase):
    def test_veto_cannot_authorize_existing_rejection(self):
        rejected = {'authorized': False, 'policy_id': 'p', 'confidence': 0.0}
        self.assertFalse(apply_type_veto(rejected, .99)['authorized'])
        accepted = {'authorized': True, 'policy_id': 'p', 'confidence': 1.0}
        self.assertFalse(apply_type_veto(accepted, .49)['authorized'])
        self.assertTrue(accepted['authorized'])
        self.assertTrue(apply_type_veto(accepted, .5)['authorized'])
        with self.assertRaises(ValueError):
            apply_type_veto(accepted, float('nan'))


if __name__ == '__main__':
    unittest.main()
