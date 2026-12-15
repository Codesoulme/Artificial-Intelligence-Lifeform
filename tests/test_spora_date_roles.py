from copy import deepcopy
import unittest

from scripts import audit_spora_date_roles as trial
from scripts import score_spora_date_roles as score


class DateRoleTests(unittest.TestCase):
    def test_matched_views(self):
        targets = [(17, 23, 24, 30), (21, 30, 8, 17), (7, 23, 13, 29), (26, 44, 5, 23)]
        for i, (case, answers) in enumerate(zip(trial.HOLDOUT, targets, strict=True), 8):
            events = trial.base.build(case)
            rows = trial.paired(case, events, i)
            self.assertEqual([r['expected'] for r in rows[::2]], list(answers))
            for a, b in zip(rows[::2], rows[1::2], strict=True):
                self.assertEqual(a['mode'], 'plain')
                self.assertEqual(b['mode'], 'roles')
                self.assertEqual(b['text'].count('收信日：'), 2)
                self.assertEqual(b['text'].count('事实日：'), 2)
                plain = b['text'].replace('收信日：', '').replace('事实日：', '')
                self.assertEqual(dict(b, text=plain, mode='plain'), a)
                self.assertEqual(a['receipt'], events[1+a['stage']]['event_hash'])
                self.assertEqual(a['visible'], ['乙', '丙'] if a['stage'] else ['甲', '乙'])
            for j in (0, 1, 4, 5):
                self.assertEqual(rows[j]['text'].splitlines()[:2], rows[j+2]['text'].splitlines()[:2])
                self.assertEqual(rows[j]['kind'], 'single')
                self.assertEqual(rows[j+2]['kind'], 'sum')

    def test_future_change_invisible(self):
        case = trial.HOLDOUT[0]
        changed = (*case[:5], 90, (23, 96))
        a, b = [trial.paired(c, trial.base.build(c), 8) for c in (case, changed)]
        for row, other in zip(a[:4], b[:4]):
            self.assertNotIn(trial.base.LATE, row['text'])
            self.assertNotIn('更正', row['text'])
            for k in ('text', 'expected', 'sources', 'visible'):
                self.assertEqual(row[k], other[k])
        self.assertNotEqual(a[-1]['expected'], b[-1]['expected'])

    def test_changed_receipt(self):
        case = trial.HOLDOUT[1]
        events = deepcopy(trial.base.build(case))
        events[1]['event_hash'] = '0'*64
        with self.assertRaises(ValueError):
            trial.paired(case, events, 9)


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.rows, self.labels, self.info = {}, {}, {}
        for name, (cases, stage, view) in score.GROUPS.items():
            self.rows[name] = [dict(case=i, stage=stage, mode=view, kind=k)
                               for i in cases for k in ('single', 'sum')]
            self.labels[name] = ['111R1', '111A1'] * 4
            self.info[name] = [dict(ended=True, status='observed', body=True) for _ in range(8)]

    def grade(self):
        return score.grade(self.rows, self.labels, self.info)

    def test_different_passes_do_not_pair(self):
        self.labels['test-0-roles'][0] = '101R0'
        self.labels['test-1-roles'][2] = '1??R0'
        self.labels['test-1-roles'][1] = '011S0'
        stats = self.grade()
        group = stats['test/single/roles']
        self.assertEqual(group['pairs'], [10, 11])
        self.assertEqual(group['after']['correct'], 4)
        self.assertEqual(group['after']['strict'], 3)
        self.assertEqual(group['after']['date'], {'1': 3, '?': 1})
        self.assertEqual(stats['test/sum/roles']['after']['operations'], {'A': 3, 'S': 1})
        self.assertEqual(stats['dev/single/roles']['pairs'], [4, 5, 6, 7])

    def test_incomplete_is_not_a_pass(self):
        self.info['dev-0-plain'][0]['ended'] = False
        with self.assertRaises(ValueError):
            self.grade()
        self.labels['dev-0-plain'][0] = '-----'
        group = self.grade()['dev/single/plain']
        self.assertEqual(group['before']['truncated'], 1)
        self.assertNotIn(4, group['pairs'])

    def test_reject_contradictions_and_shuffled_rows(self):
        for code in ('101R1', '11?R1', '111A1', '111X0', '-----'):
            self.labels['test-0-roles'][0] = code
            with self.subTest(code=code), self.assertRaises(ValueError):
                self.grade()
        self.labels['test-0-roles'][0] = '111R1'
        self.rows['test-0-roles'].reverse()
        with self.assertRaises(ValueError):
            self.grade()
