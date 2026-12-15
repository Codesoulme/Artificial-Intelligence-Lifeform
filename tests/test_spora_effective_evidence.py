from copy import deepcopy
import unittest

from scripts import audit_spora_effective_evidence as trial
from scripts import score_spora_effective_evidence as score


class EffectiveEvidenceTests(unittest.TestCase):
    def test_matched_views_and_hand_targets(self):
        targets = [(12, 16, 18, 22), (25, 33, 11, 19), (9, 23, 17, 31), (18, 39, 6, 27)]
        for i, (case, (old, total, new, revised)) in enumerate(zip(trial.NEW, targets, strict=True)):
            events = trial.base.build(case)
            rows = trial.conditions(case, events, i)
            self.assertEqual([r['expected'] for r in rows], [old, total, new, new, revised, revised])
            for row in rows[:2]:
                self.assertEqual(row['visible'], ['甲', '乙'])
                self.assertEqual(row['receipt'], events[1]['event_hash'])
                self.assertNotIn('更正', row['text'])
            for full, active in (rows[2:4], rows[4:]):
                self.assertEqual(full['visible'], ['甲', '乙', '丙'])
                self.assertEqual(active['visible'], ['乙', '丙'])
                self.assertEqual(active['receipt'], events[2]['event_hash'])
                self.assertEqual(active['text'], full['text'].split('\n', 1)[1])
                self.assertIn(f'共计为{case[4]}{case[2]}。', active['text'])
                self.assertEqual(active['sources'], full['sources'])
                self.assertEqual(active['kind'], full['kind'])

    def test_later_change_cannot_leak(self):
        original = trial.NEW[0]
        changed = (*original[:5], 80, (16, 84))
        a, b = [trial.conditions(c, trial.base.build(c), 0) for c in (original, changed)]
        for key in ('text', 'sources', 'expected', 'visible'):
            self.assertEqual([r[key] for r in a[:2]], [r[key] for r in b[:2]])
        self.assertEqual(b[-1]['expected'], 84)

    def test_incomplete_or_wrong_receipt(self):
        case = trial.NEW[0]
        events = trial.base.build(case)
        book = trial.study.repair.RepairBook.replay(events, trial.base.receipt.distinct)
        for pin in (events[0]['event_hash'], '0'*64, None):
            with self.subTest(pin=pin), self.assertRaises(ValueError):
                trial.effective_events(book, case, pin)

    def test_reject_changed_evidence(self):
        case = trial.NEW[0]
        events = trial.base.build(case)
        bad = deepcopy(events)
        bad[1]['payload']['request']['value'] = '99'
        for history in (bad, events[:2], events[::-1]):
            with self.assertRaises(ValueError):
                trial.conditions(case, history, 0)
        with self.assertRaises(ValueError):
            trial.conditions((*case[:-1], (16, 21)), events, 0)

    def test_reviewer_checks_pairs_against_parent_and_new_history(self):
        old, new = trial.base.CASES[0], trial.NEW[0]
        events = trial.base.build(old)
        prior = [trial.base.plans(old, events)]
        rows = {'regression': trial.conditions(old, events, 0)[3::2],
                'after-a': trial.conditions(new, trial.base.build(new), 4)[2:], 'after-b': []}
        score.check_views(rows, prior)
        for name, field in [('regression', 'receipt'), ('after-a', 'expected'), ('after-a', 'text')]:
            bad = deepcopy(rows)
            bad[name][-1][field] = 'changed'
            with self.assertRaisesRegex(ValueError, 'Unmatched'):
                score.check_views(bad, prior)


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.rows, self.labels, self.info = {}, {}, {}
        for name, entries in score.LAYOUT.items():
            self.rows[name] = [dict(case=i, kind=k, mode=v, stage=int(v != 'shared'))
                               for i, k, v in entries]
            self.labels[name] = [['11', False, 'active-add' if k == 'sum' else None]
                                 for _, k, _ in entries]
            self.info[name] = [dict(ended=True, status='observed', body=True) for _ in entries]
        self.previous = dict(labels=[['11']*8 for _ in range(4)], obsolete=[[False]*4 for _ in range(4)])

    def grade(self):
        return score.grade(self.rows, self.labels, self.info, self.previous)

    def test_same_before_used_for_both_pairs(self):
        self.labels['before'][0][0] = '10'
        self.labels['after-a'][4] = ['00', True, None]
        self.labels['after-a'][3] = ['--', False, None]
        self.info['after-a'][3]['ended'] = False
        self.labels['regression'][1] = ['00', False, 'other']
        report = self.grade()
        single = report['new/single']
        self.assertEqual(single['shared']['strict'], 3)
        self.assertEqual(single['history']['pairs'], 2)
        self.assertEqual(single['history']['stale'], 1)
        self.assertEqual(single['active']['pairs'], 3)
        self.assertEqual(single['correct'], dict(gain=1, loss=0))
        self.assertEqual(report['new/sum']['active']['truncated'], 1)
        self.assertEqual(report['new/sum']['active']['operations'], {'active-add': 3})
        self.assertEqual(report['old/sum']['strict'], dict(gain=0, loss=1))

    def test_reject_invalid_annotations_and_order(self):
        for label in (['00', True, None], ['--', False, None], ['11', False, 'active-add']):
            self.labels['before'][0] = label
            with self.assertRaises(ValueError):
                self.grade()
        self.labels['before'][0] = ['11', False, None]
        self.rows['after-a'].reverse()
        with self.assertRaisesRegex(ValueError, 'order'):
            self.grade()
