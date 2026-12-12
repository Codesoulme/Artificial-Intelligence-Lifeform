import unittest

from scripts.split_spora_state_response import filtered_payload


class StateResponseSplitTests(unittest.TestCase):
    def test_domains_are_isolated(self):
        for domain in ('location', 'role', 'purchase'):
            for split in ('train', 'dev', 'heldout'):
                with self.subTest(domain=domain, split=split):
                    payload = filtered_payload(domain, split)
                    key = 'scenarios' if split == 'heldout' else 'examples'
                    self.assertTrue(payload[key])
                    marker = {
                        'location': '"locations"',
                        'role': '"roles"',
                        'purchase': '"purchase"',
                    }[domain]
                    if split == 'heldout':
                        self.assertTrue(all(
                            marker in row['turns'][0]['question']
                            for row in payload[key]
                        ))
                    else:
                        self.assertTrue(all(
                            marker in row['messages'][0]['content']
                            for row in payload[key]
                        ))


if __name__ == '__main__':
    unittest.main()
