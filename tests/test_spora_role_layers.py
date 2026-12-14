import unittest

import torch

from scripts.audit_spora_role_layers import recount, seen_order
from spora import research_role_layers as study
from spora.research_evidence_owner import fit_roles


FRAME = ['{x}有{a}，{y}有{b}，请填持有{q}的人的{topic}', '钢笔', '铅笔', '某支笔']


class LayerProbeTests(unittest.TestCase):
    def setUp(self):
        self.rows = list(study.crossed([FRAME], ['地址', '职位']))
        self.labels = [y for _, y in self.rows]

    def test_rebinding_changes_label_but_renaming_does_not(self):
        self.assertEqual(len(set(s for s, _ in self.rows)), 48)
        self.assertEqual(self.rows[0], ('甲有钢笔，乙有铅笔，请填持有钢笔的人的地址', 0))
        self.assertEqual(self.rows[3], ('甲有铅笔，乙有钢笔，请填持有钢笔的人的地址', 1))
        self.assertEqual(self.rows[6], ('乙有钢笔，甲有铅笔，请填持有钢笔的人的地址', 0))
        self.assertEqual(self.labels.count(2), 16)

    def test_perfect_and_query_only_predictions(self):
        result = study.paired(self.labels, self.labels)
        self.assertEqual((result['requested'], result['rebound'], result['square']), (16, 16, 8))
        result = study.paired(self.labels, [0, 1, 2] * 16)
        self.assertEqual((result['requested'], result['rebound'], result['square']), (8, 0, 0))
        self.assertEqual(result['correct'], 32)
        self.assertEqual(result['invented'], 0)

    def test_flip_axes_and_abstention(self):
        for step, metric in [(24, 'topic_flips'), (12, 'length_flips'), (6, 'name_flips')]:
            pred = [(i//step) % 2 for i in range(48)]
            result = study.paired(self.labels, pred)
            self.assertEqual(result[metric], 24)
            self.assertEqual(sum(v for k, v in result.items() if k.endswith('_flips')), 24)
            self.assertEqual(result['invented'], 16)
        abstain = study.paired(self.labels, [2] * 48)
        self.assertEqual((abstain['missed'], abstain['invented']), (32, 0))

    def test_malformed_or_reordered_data_rejected(self):
        with self.assertRaises(ValueError):
            study.paired(self.labels[::-1], self.labels)
        with self.assertRaises(ValueError):
            list(study.crossed([FRAME], ['a', 'a']))
        with self.assertRaises(ValueError):
            list(study.crossed([['{x}', *FRAME[1:]]], ['a', 'b']))

    def test_selection_prefers_complete_squares_then_fewer_wrong_assignments(self):
        scores = {k: dict(square=0, invented=0, correct=90, name_flips=0) for k in study.KEYS}
        self.assertEqual(study.select(scores), study.KEYS[0])
        scores[study.KEYS[1]].update(square=1, invented=2)
        scores[study.KEYS[2]].update(square=1, invented=1, correct=50)
        self.assertEqual(study.select(scores), study.KEYS[2])

    def test_independent_fits_match_reference(self):
        x = torch.arange(1, 37, dtype=torch.float32).reshape(6, 2, 3)
        y = [0, 1, 2] * 2
        w = study.fit(x, y)
        for i in range(2):
            torch.testing.assert_close(w[i], fit_roles(x[:, i], y))

    def test_scalar_audit_agrees_on_partial_and_perfect_squares(self):
        labels = self.labels * 4
        pred = labels.copy()
        for i in range(0, 100, 7):
            pred[i] = (pred[i]+1) % 3
        counts, frames = recount(pred)
        self.assertEqual(counts, study.paired(labels, pred))
        self.assertEqual(sum(frames), counts['square'])
        self.assertEqual(frames[-1], 8)
        with self.assertRaises(ValueError):
            recount(pred[:-1])

    def test_confirmation_order_uses_additions_not_prediction_values(self):
        frames = list('lkjihgfedcba')
        steps = [dict(name=f'add{i}', units=dict.fromkeys(frames[:i])) for i in range(13)]
        self.assertEqual(seen_order(steps), list(reversed(range(12))))
        steps[4]['units'].pop('k')
        with self.assertRaises(ValueError):
            seen_order(steps)
