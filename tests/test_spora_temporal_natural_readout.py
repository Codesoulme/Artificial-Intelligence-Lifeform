from copy import deepcopy
import unittest

from scripts import audit_spora_temporal_natural_readout_20261215 as trial
from scripts.score_spora_temporal_natural_readout import grade


class TemporalReadoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.histories = [trial.build(case) for case in trial.CASES]
        cls.groups = [trial.plans(case, history)
                      for case, history in zip(trial.CASES, cls.histories, strict=True)]

    def test_hand_checked_targets_and_source_order(self):
        targets = [(13, 21, 19, 27), (15, 21, 7, 13), (24, 33, 30, 39), (16, 23, 5, 12)]
        for group, expected in zip(self.groups, targets, strict=True):
            self.assertEqual([r['expected'] for r in group], [v for v in expected for _ in range(2)])
            self.assertEqual([r['sources'] for r in group], [['甲']]*2 + [['甲', '乙']]*2
                             + [['丙']]*2 + [['丙', '乙']]*2)

    def test_visible_evidence_and_question_are_matched(self):
        for case, group, events in zip(trial.CASES, self.groups, self.histories, strict=True):
            person, activity, unit, first, second, revised, _ = case
            records = [f'2026-03-12收到消息，2026-03-11{person}{activity}共计为{first}{unit}。',
                       f'2026-03-12收到消息，2026-03-12{person}{activity}共计为{second}{unit}。',
                       f'2026-03-14收到消息，2026-03-11{person}{activity}共计更正为{revised}{unit}。']
            for j, row in enumerate(group):
                stage, kind, mode = j//4, trial.QUESTIONS[j%4//2], trial.MODES[j%2]
                self.assertEqual((row['stage'], row['kind'], row['mode']), (stage, kind, mode))
                self.assertEqual(row['receipt'], events[stage+1]['event_hash'])
                lines = records[:stage+2]
                if mode == 'attributed':
                    lines = [f'【记录{k}】{s}' for k, s in zip('甲乙丙', lines)]
                when = '2026-03-11' if kind == 'single' else '2026-03-11和2026-03-12两天合计'
                self.assertEqual(row['text'].splitlines(), lines + [
                    f'根据已收到的消息，{when}{person}{activity}有多少{unit}？'])

    def test_future_correction_cannot_rewrite_earlier_questions(self):
        changed = (*trial.CASES[0][:5], 99, (21, 107))
        rows = trial.plans(changed, trial.build(changed))
        for key in ('text', 'expected', 'sources'):
            self.assertEqual([r[key] for r in rows[:4]], [r[key] for r in self.groups[0][:4]])
        self.assertEqual(rows[-1]['expected'], 107)

    def test_reject_wrong_fixture_hash_and_totals(self):
        case = trial.CASES[0]
        bad = deepcopy(self.histories[0])
        bad[1]['event_hash'] = '0'*64
        for events in (bad, self.histories[0][:-1], self.histories[1]):
            with self.assertRaises(ValueError):
                trial.plans(case, events)
        with self.assertRaisesRegex(ValueError, 'target mismatch'):
            trial.plans((*case[:-1], (21, 21)), self.histories[0])

    def test_paired_scoring_and_truncation(self):
        labels = [['11']*8 for _ in self.groups]
        info = [[dict(ended=True) for _ in group] for group in self.groups]
        old = [[False]*4 for _ in self.groups]
        labels[0][4], old[0][0] = '00', True
        labels[1][0] = '10'
        labels[2][4], info[2][4]['ended'] = '--', False
        labels[3][7] = '01'
        scores = grade(self.groups, labels, old, info)
        cell = scores['single/raw']
        self.assertEqual((cell['pairs'], cell['obsolete']), (1, 1))
        self.assertEqual(cell['before']['correct'], 4)
        self.assertEqual(cell['after']['truncated'], 1)
        self.assertEqual(scores['sum/attributed']['after']['supported'], 4)
        self.assertEqual(scores['sum/attributed']['pairs'], 3)
        self.assertEqual(scores['single/attributed']['pairs'], 4)
        with self.assertRaisesRegex(ValueError, 'order'):
            grade([self.groups[0][::-1], *self.groups[1:]], labels, old, info)
        old[2][0] = True
        with self.assertRaisesRegex(ValueError, 'Obsolete'):
            grade(self.groups, labels, old, info)
