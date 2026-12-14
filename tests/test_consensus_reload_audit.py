import unittest

from scripts.deepseek_named_binding_probe import KEYS
from scripts.deepseek_spora_consensus_reload_audit import build_expectations


class ConsensusReloadAuditTests(unittest.TestCase):
    def test_records_only_verified_written_events(self):
        key = KEYS[0]
        row = {'case': {'index': 0, 'value': '茶'},
               'observed': {'value': '茶', 'address_ok': True, 'predicted_address': [key, key],
                            'result': {'history_time': 0, 'current_write': True,
                                       'source': 'direct', 'action': 'new'}}}
        events, current = build_expectations([row])
        self.assertEqual(events[0]['key'], key)
        self.assertEqual(current, {0: '茶'})
        bad = {**row, 'observed': {**row['observed'], 'predicted_address': [key + 1, key + 1]}}
        with self.assertRaisesRegex(ValueError, 'address'):
            build_expectations([bad])
        rejected = {'case': {'index': None}, 'observed': {'result': {'history_time': 1}}}
        with self.assertRaisesRegex(ValueError, 'event'):
            build_expectations([rejected])


if __name__ == '__main__':
    unittest.main()
