import unittest

from scripts.audit_spora_ui_shortform import assess, review_mixed


class ShortFormTests(unittest.TestCase):
    raw = '["row", ["crop","crop"], ["pin","pin"]]'
    expected = [('crop', 'crop'), ('pin', 'pin')]

    def test_single_array_in_prose_only_counts_in_mixed_review(self):
        message = 'Options\n```json\n' + self.raw + '\n```'
        self.assertFalse(assess(message, self.expected, 'row')['passed'])
        self.assertTrue(review_mixed(message, self.expected, 'row')['passed'])
        self.assertFalse(review_mixed(message + '\n' + self.raw, self.expected, 'row')['passed'])

    def test_no_inferred_layout_or_repaired_payload(self):
        for raw in ('[]', self.raw.replace('row', 'col'), self.raw.replace('pin', 'lock'),
                    self.raw.replace('pin', 'crop'), self.raw.replace('pin', 'light'),
                    self.raw[:-1], '["row",["crop"],["pin"]]'):
            with self.subTest(raw=raw):
                self.assertFalse(review_mixed(raw, self.expected, 'row')['passed'])
