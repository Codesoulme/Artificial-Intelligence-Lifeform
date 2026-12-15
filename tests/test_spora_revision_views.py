import unittest

from scripts import audit_spora_revision_views as trial
from scripts import score_spora_revision_views as score


class RevisionViewsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.events = [trial.base.build(case) for case in trial.CASES]
        cls.groups = trial.groups(cls.events)

    def test_shared_prefix_and_matched_corrections(self):
        self.assertEqual([len(g) for g in self.groups.values()], [8, 8, 8])
        for row in self.groups['before']:
            self.assertEqual(row['mode'], 'shared')
            self.assertNotIn('更正', row['text'])
            self.assertNotIn(trial.base.LATE, row['text'])
        for group in ('after-a', 'after-b'):
            rows = self.groups[group]
            for full, active in zip(rows[::2], rows[1::2], strict=True):
                self.assertEqual(full['text'].splitlines()[1:], active['text'].splitlines())
                self.assertEqual(full['visible'], ['甲', '乙', '丙'])
                self.assertEqual(active['visible'], ['乙', '丙'])
                for key in ('case', 'kind', 'sources', 'expected', 'receipt'):
                    self.assertEqual(full[key], active[key])

    def test_independent_replay(self):
        for rows in self.groups.values():
            for row in rows:
                events = self.events[row['case']-12]
                self.assertEqual(score.target(row, events)[0], row['expected'])
                for key, value in [('expected', 0), ('receipt', ''), ('sources', []), ('visible', [])]:
                    with self.subTest(key=key), self.assertRaises(ValueError):
                        score.target(dict(row, **{key: value}), events)

    def test_unique_integer(self):
        for body in (r'\boxed{18}', r'\boxed{ 18 本 }', r'\boxed{18 \text{ 本 }}'):
            self.assertEqual(score.boxed(body, '本'), 18)
        for body in ('18', r'\boxed{18个}', r'\boxed{18+5}', r'\boxed{18} \boxed{23}'):
            self.assertIsNone(score.boxed(body, '本'))

    def test_truncated_and_ambiguous_basis(self):
        item = dict(row=dict(kind='sum'), answer=None)
        with self.assertRaises(ValueError):
            score.check_code(item, '111A1')
        item['answer'] = 'example'
        for code in ('-----', '111R1', '1?1A1', '?11A1', '001A1'):
            with self.assertRaises(ValueError):
                score.check_code(item, code)

    def test_matched_gain_loss_and_missing_review(self):
        items, labels = {}, {}
        for rows in self.groups.values():
            for row in rows:
                key = row['case'], row['kind'], row['mode']
                items[key] = dict(row=row, number=row['expected'], expected=row['expected'],
                                  answer='example', truncated=False)
                labels[key] = '111R1' if row['kind'] == 'single' else '111A1'
        labels[12, 'sum', 'history'] = '1?1A0'
        items[13, 'sum', 'active']['number'] = None
        group = score.grade(items, labels)['sum/active']
        self.assertEqual((group['strict_gain'], group['strict_loss'], group['pairs']), (1, 1, 3))
        labels.popitem()
        with self.assertRaises(ValueError):
            score.grade(items, labels)

    def test_consistent_stale_answers_are_not_successes(self):
        items = {}
        for rows in self.groups.values():
            for row in rows:
                expected, _, context = score.target(row, self.events[row['case']-12])
                items[row['case'], row['mode'], row['kind']] = dict(
                    row=row, number=expected, expected=expected, context=context)
        for kind in ('single', 'sum'):
            items[12, 'history', kind]['number'] = items[12, 'shared', kind]['expected']
        items[13, 'history', 'single']['number'] = None
        items[14, 'history', 'sum']['number'] += 1
        self.assertEqual(score.paired_numbers(items)['history'], dict(
            both_correct=1, both_stale=1, inconsistent=1, unresolved=1))
        one = items[12, 'history', 'sum']
        one['row'] = dict(one['row'], receipt='unrelated')
        with self.assertRaisesRegex(ValueError, 'Unmatched'):
            score.paired_numbers(items)
