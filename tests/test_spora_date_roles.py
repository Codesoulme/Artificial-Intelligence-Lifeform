from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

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

    def test_bound_review_rejects_reassignment(self):
        bound = {name: [dict(row=dict(row, expected=30), code=code, meta=meta,
                             sequence=score.digest([index]), offset=index, batch=name)
                        for index, (row, code, meta) in enumerate(zip(group, self.labels[name], self.info[name]))]
                 for name, group in self.rows.items()}
        pin = score.digest(bound)
        self.assertEqual(score.aggregate(bound, pin), self.grade())
        for key, value in [('sequence', score.digest([1])), ('batch', 'test-1-roles'), ('code', '000R0'),
                           ('meta', dict(self.info['test-1-plain'][0], ended=False)),
                           ('row', dict(self.rows['test-1-plain'][0], expected=31))]:
            changed = deepcopy(bound)
            changed['test-1-plain'][0][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'bindings'):
                score.aggregate(changed, pin)

    def test_reused_offsets_and_same_length_swap(self):
        root, parent = Path('current'), Path('prior')
        review = dict(source='synthetic_project_review', plan='current', result='result', labels=self.labels)
        prior_rows = {'before': [], 'after-a': [], 'after-b': []}
        for name, group in self.rows.items():
            for i, row in enumerate(group):
                row.update(prompt=f'{name}-{i}', expected=i)
                if name == 'dev-0-plain':
                    prior_rows['before'].append(dict(row, mode='shared'))
                if name == 'dev-1-plain':
                    prior_rows['after-a' if i < 4 else 'after-b'].extend(
                        [dict(row, mode='history'), dict(row, mode='active')])
        files = {}
        for folder, groups in [(root, self.rows), (parent, prior_rows)]:
            files[folder/'plan.json'] = dict(rows=groups, synthetic=True, parent='prior')
            files[folder/'reference.json'] = {}
            summary = {}
            for name, rows in groups.items():
                files[folder/(name+'.json')] = dict(sequences=[[i] for i in range(len(rows))])
                summary[name] = [dict(ended=True, status='observed', body=True, length=1) for _ in rows]
            files[folder/'result.json'] = dict(protocol=dict(plan=str(folder)), summary=summary,
                                               files=dict.fromkeys([*groups, 'reference'], 'pin'))
        with patch.object(score, 'pinned', side_effect=lambda path, pin: files[path]):
            bound = score.records(root, parent, review)
            self.assertEqual(score.aggregate(bound, score.digest(bound)), self.grade())
            self.assertEqual([r['offset'] for r in bound['dev-1-plain']], [1, 3, 5, 7]*2)
            self.assertEqual(sum(r['reused'] for g in bound.values() for r in g), 16)
            seq = files[parent/'after-a.json']['sequences']
            seq[1], seq[3] = seq[3], seq[1]
            with self.assertRaisesRegex(ValueError, 'bindings'):
                score.aggregate(score.records(root, parent, review), score.digest(bound))
            prior_rows['before'][0]['expected'] += 1
            with self.assertRaisesRegex(ValueError, 'baseline'):
                score.records(root, parent, review)
