import unittest
import torch

from scripts.deepseek_spora_general_locator_transaction import combine_gate, legacy_guard_agrees, locator_consensus


class GeneralLocatorTransactionTests(unittest.TestCase):
    def test_consensus_requires_same_nonempty_span(self):
        a = torch.tensor([False, True, True, False])
        self.assertTrue(locator_consensus(a, a.clone()))
        self.assertFalse(locator_consensus(a, torch.tensor([False, True, False, False])))
        self.assertFalse(locator_consensus(torch.zeros(4, dtype=torch.bool), torch.zeros(4, dtype=torch.bool)))
        self.assertFalse(locator_consensus(a, torch.ones(4)))

    def test_any_failed_guard_rejects_and_never_upgrades_old_rejection(self):
        accepted = {'authorized': True, 'policy_id': 'p', 'confidence': 1.0}
        self.assertTrue(combine_gate(accepted, address_ok=True, identity_ok=True, probability=.5)['authorized'])
        self.assertFalse(combine_gate(accepted, address_ok=True, identity_ok=False, probability=.9)['authorized'])
        self.assertFalse(combine_gate(accepted, address_ok=False, identity_ok=True, probability=.9)['authorized'])
        self.assertFalse(combine_gate(accepted, address_ok=True, identity_ok=True, probability=.49)['authorized'])
        self.assertFalse(combine_gate({**accepted, 'authorized': False}, address_ok=True,
                                      identity_ok=True, probability=.9)['authorized'])
        with self.assertRaises(ValueError):
            combine_gate(accepted, address_ok=True, identity_ok=True, probability=float('nan'))

    def test_legacy_guard_requires_explicit_identity_and_same_address(self):
        valid = {'identity_guard_ok': True, 'address_ok': True, 'predicted_address': [6, 6]}
        self.assertTrue(legacy_guard_agrees(valid, [6, 6]))
        self.assertFalse(legacy_guard_agrees(valid, [7, 7]))
        self.assertFalse(legacy_guard_agrees({**valid, 'identity_guard_ok': False}, [6, 6]))
        self.assertFalse(legacy_guard_agrees(valid, None))


if __name__ == '__main__':
    unittest.main()
