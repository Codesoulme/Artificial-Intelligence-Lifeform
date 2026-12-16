from collections import Counter
import unittest

from scripts import probe_spora_roster_references as probe
from scripts.check_spora_roster_references import path, reference
from scripts import check_spora_roster_polarity as polarity


class ReferenceTests(unittest.TestCase):
    def test_consistent_errors_are_not_correct(self):
        self.assertEqual(len(set(polarity.cases())), 64)
        scores = polarity.metrics(['pos0']*64)['前者']
        self.assertEqual(scores, dict(correct=8, complete=0, consistent=8, both=4, first=0, last=0))
        with self.assertRaises(ValueError):
            polarity.metrics(['pos0']*63)

    def test_balanced_disjoint_material(self):
        train = list(probe.calibration())
        self.assertEqual(Counter(y for _, y in train), {i: 8 for i in range(6)})
        self.assertFalse(any('第一位' in t or '第二位' in t for t, _ in train))
        tests = list(probe.cases())
        self.assertEqual(len(set(map(probe.prompt, tests))), 120)
        for split in ('dev', 'held'):
            subset = [r for r in tests if r['split'] == split]
            self.assertEqual(Counter(r['mode'] for r in subset),
                             dict(name=12, relative=12, digit=12, chinese=12, empty=4, both=4, missing=4))
            for r in subset:
                start, stop, text = probe.evidence(r['record'], r['task'], r['names'])
                self.assertEqual((r['gold'], start, stop), reference(r))
                self.assertNotIn(text, [t for t, _ in train])

    def test_conflicting_evidence(self):
        names = ['夏', '宋']
        with self.assertRaises(ValueError):
            probe.evidence('夏负责领队，宋负责领队', '领队', names)
        self.assertEqual(probe.evidence('宋负责领队', '巡场', names), (None, None, None))
        self.assertEqual(probe.lexical('领队由甲负责而非乙'), 'unknown')
        self.assertEqual(probe.lexical('无人负责领队'), 'empty')

    def test_reversed_history(self):
        for names in (['夏', '宋'], ['宋', '夏']):
            for kind in (*probe.KINDS, 'missing', 'unknown'):
                self.assertEqual(probe.timeline(names, kind), path(kind, names))
            self.assertNotEqual(probe.timeline(names, 'name0'), probe.timeline(names, 'pos0'))

    def test_tie_and_incomplete_calibration(self):
        x = probe.torch.ones(3)
        with self.assertRaises(ValueError):
            probe.fit_reference([('a', 0)], {'a': x})
        head = x, probe.torch.zeros(3, 6).double()
        self.assertEqual(probe.classify('a', {'a': x}, head)[0], 'unknown')
