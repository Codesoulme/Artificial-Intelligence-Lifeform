import unittest

from scripts import audit_spora_cutoff_boundaries as audit


class BoundaryTests(unittest.TestCase):
    def test_only_comma_changes(self):
        rows = audit.inputs()
        for a, b in zip(rows[-48:-24], rows[-24:], strict=True):
            self.assertEqual(a[0], 'joined')
            self.assertEqual(b[0], 'split')
            self.assertEqual(a[1], b[1].replace('，', ''))
            self.assertEqual(a[2], b[2])
            self.assertEqual(b[1].count('，'), 1)
            for view in audit.trial.views(b[1])['local']:
                self.assertEqual(view.count('日期'), 1)
            for view in audit.trial.views(a[1])['local']:
                self.assertEqual(view.count('日期'), 2)

    def test_same_totals_can_hide_broken_pairs(self):
        a, b = [0, 1, 2]*8, [0, 1, 2]*8
        a[0], b[3] = 1, 1
        self.assertEqual(audit.paired(dict(choices=a), dict(choices=b)),
                         dict(gained=1, lost=1, both=22, neither=0, stable_groups=6))
