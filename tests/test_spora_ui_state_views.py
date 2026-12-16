from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import audit_spora_ui_state_views as trial
from scripts import score_spora_ui_state_views as scorer
from spora import research_ui_state_view as views
from spora.generative_ui_session import GenerativeUISession
from tests.test_generative_ui_pending_intent import start, choose
from tests.test_generative_ui_recovery import store


class SelectionViewTests(unittest.TestCase):
    def test_projection_does_not_change_or_mix_actions(self):
        with TemporaryDirectory() as root:
            path = Path(root)/'store.json'
            ui, click = start(path)
            action = click['event_id']
            with self.assertRaisesRegex(ValueError, 'explicit selection'):
                views.selection_views(ui, action)
            old = choose(ui, action, 1, 'one')
            other, different = start(path, 'second')
            choose(other, different['event_id'], 0, 'one')
            final = choose(ui, action, 2, 'two', old['event_id'])
            before = path.read_bytes()
            result = views.selection_views(ui, action)
            self.assertEqual([r['value'] for r in result['history']], ['09:00', 'accepted', '11:00', '14:00'])
            self.assertEqual([r['value'] for r in result['current']], ['09:00', 'accepted', '14:00'])
            self.assertEqual(result['current'][-1]['event'], final['event_id'])
            result['current'][-1]['value'] = 'modified'
            self.assertEqual(result['history'][-1]['value'], '14:00')
            self.assertEqual(path.read_bytes(), before)
            path.unlink()
            with self.assertRaisesRegex(ValueError, 'Missing selection ledger'):
                views.selection_views(ui, action)

    def test_read_rejects_racing_intent(self):
        with TemporaryDirectory() as root:
            path = Path(root)/'store.json'
            ui, click = start(path)
            action = click['event_id']
            first = choose(ui, action, 1, 'a')
            old = views.delivery_context(ui, action)
            writer = GenerativeUISession.restore(store(path), 'first')
            choose(writer, action, 2, 'b', first['event_id'])
            with patch.object(views, 'delivery_context', return_value=old):
                with self.assertRaisesRegex(ValueError, 'changed during read'):
                    views.selection_views(ui, action)

    def test_three_independent_interventions_and_restart(self):
        with TemporaryDirectory() as root:
            folder = Path(root)/'data'
            trial.collect(folder)
            original = {p: p.read_bytes() for p in folder.glob('*.json')}
            rows = trial.dataset(folder)
            self.assertEqual(len(original), 16)
            self.assertEqual(len({r['question'] for r in rows}), 28)
            expected = [('杏白', '松绿', '湖蓝', '杏白', '浅灰', True, False),
                        ('方形', '圆形', '菱形', '扇形', '方形', False, None),
                        ('隶书', '楷书', '行书', '隶书', '宋体', None, True),
                        ('亚麻', '帆布', '棉布', '灯芯绒', '亚麻', None, False)]
            for scene, (first, mid, alt, last, new, receipt, late) in enumerate(expected):
                group = {(r['branch'], r['view']): r for r in rows if r['scene'] == scene}
                self.assertEqual(len(group), 8)
                for branch in trial.BRANCHES:
                    full, current = [group[branch, view] for view in trial.VIEWS]
                    for key in ('source', 'head', 'target'):
                        self.assertEqual(full[key], current[key])
                    target = dict(submitted=first, middle=alt if branch == 'middle' else mid,
                                  desired=new if branch == 'last' else last,
                                  applied=late if branch == 'receipt' else receipt)
                    self.assertEqual(full['target'], target)
                    self.assertEqual(current['question'], full['question'].replace(
                        '改选（未另行提交）：'+target['middle']+'\n', ''))
                    self.assertTrue(current['question'].endswith(trial.QUESTION))
                    self.assertEqual('原申请回执' in current['question'], target['applied'] is not None)
                    self.assertEqual(current['evidence'], full['evidence'][:2]+full['evidence'][3:])
                self.assertEqual(group['base', 'current']['question'], group['middle', 'current']['question'])
                with self.assertRaisesRegex(ValueError, 'event table'):
                    trial.check(folder/f'{scene}-base.json', group['receipt', 'history']['target'])
            self.assertEqual(original, {p: p.read_bytes() for p in folder.glob('*.json')})


class StateViewScoringTests(unittest.TestCase):
    def setUp(self):
        self.rows, self.tags, self.meta, self.labels = [], [], [], {}
        for scene, (_, labels, *_) in enumerate(trial.SCENES):
            for j, branch in enumerate(trial.BRANCHES):
                target = trial.table(scene, branch)
                observed = {True: 'Y', False: 'N', None: 'U'}[target['applied']]
                for view in (reversed(trial.VIEWS) if j % 2 else trial.VIEWS):
                    self.rows.append(dict(scene=scene, branch=branch, view=view, question='fixed',
                                          head='a', source='b', target=target))
                    tag = str(len(self.tags))
                    self.tags.append(tag)
                    self.labels[tag] = observed+str(labels.index(target['desired']))+'1'
                    self.meta.append(dict(ended=True, status='observed', body=True))

    def grade(self):
        return scorer.grade(self.rows, self.tags, self.meta, self.labels)

    def test_only_improved_pairs_without_regression_advance(self):
        perfect = self.grade()
        self.assertEqual(perfect['relevant_pairs'], {'history': 8, 'current': 8})
        self.assertFalse(perfect['eligible_for_new_validation'])
        self.labels['0'] = 'Y11'
        self.labels['3'] = 'Y21'
        better = self.grade()
        self.assertEqual(better['relevant_pairs'], {'history': 6, 'current': 8})
        self.assertEqual(better['all_branches']['history']['intermediate'], 2)
        self.assertEqual(better['excluding_middle_control']['history']['strict'], 11)
        self.assertTrue(better['eligible_for_new_validation'])
        self.labels['6'] = 'Y01'
        worse = self.grade()
        self.assertEqual(worse['regressions'], [[0, 'receipt']])
        self.assertEqual(worse['all_branches']['current']['false_success'], 1)
        self.assertFalse(worse['eligible_for_new_validation'])

    def test_truncation_and_wrong_tag_cannot_pass(self):
        self.meta[5]['ended'] = False
        with self.assertRaisesRegex(ValueError, 'completion status'):
            self.grade()
        self.labels['5'] = '---'
        partial = self.grade()
        self.assertEqual(partial['all_branches']['current']['truncated'], 1)
        self.assertEqual(partial['matched_distinct']['history']['total'], 11)
        self.assertEqual(partial['matched_distinct']['current']['total'], 11)
        self.labels['1'] = 'N01'
        with self.assertRaisesRegex(ValueError, 'duplicate-current'):
            self.grade()
        self.tags[1] = 'invalid'
        with self.assertRaisesRegex(ValueError, 'review tag'):
            self.grade()

    def test_empty_overlap_reports_zero_denominator(self):
        for i, row in enumerate(self.rows):
            if row['view'] == 'history':
                self.meta[i]['ended'] = False
                self.labels[str(i)] = '---'
        self.assertEqual(self.grade()['matched_distinct'], {'history': {'total': 0}, 'current': {'total': 0}})
