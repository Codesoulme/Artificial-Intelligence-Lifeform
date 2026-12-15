import unittest

from scripts import verify_spora_ui_composition as verify
from spora.research_ui_effects import EffectIndex


class CompositionTests(unittest.TestCase):
    def setUp(self):
        self.records = {name: dict(effects=EffectIndex(name, tuple(enumerated)))
                        for name, enumerated in (
                            ('sort-v1', [('option-0', 'descending'), ('option-1', 'ascending')]),
                            ('filter-v1', [('option-0', 'negative'), ('option-1', 'positive')]))}

    def test_either_button_can_be_clicked(self):
        for codes in ('BD', 'DB'):
            for selected in codes:
                remaining = codes.replace(selected, '')
                row = verify.ui.click('两个操作', codes, selected, self.records, lambda _: dict(codes=remaining))
                self.assertTrue(row['correct'])
                self.assertEqual(row['events'], 6)
                self.assertEqual(row['result'], [7, 5, 0, -3, -9] if selected == 'B' else [-3, -9])

    def test_companion_button_dropped_is_detected(self):
        rows = [verify.pending.branch(self.records, codes, code, applied, lambda _: -1.)
                for _, codes in verify.ui.CASES if len(codes) == 2
                for code in codes for applied in (False, True)]
        self.assertEqual(len(verify.verify_pending(rows)), 32)
        rows[0]['correct'] = True
        with self.assertRaises(ValueError):
            verify.verify_pending(rows)

    def test_no_implicit_alias_or_completion(self):
        self.assertEqual(verify.spans.select('从大到小排')['codes'], '')
        self.assertEqual(verify.spans.select('从大到小排', aliases=True)['codes'], 'B')
        self.assertEqual(verify.spans.select('只看负数，降序，已完成只看负数')['codes'], 'DB')
        with self.assertRaises(ValueError):
            verify.ui.build('AA', self.records)
