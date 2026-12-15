import unittest

import torch

from scripts import audit_spora_ui_layout_transfer as transfer


pooling = transfer.pooling
audit = pooling.audit


class LayoutPairTests(unittest.TestCase):
    def test_split_isolation(self):
        rows = audit.capture.dataset()
        self.assertEqual(len(rows), 120)
        self.assertEqual(sum(r['split'] == 'practice' for r in rows), 48)
        transfer_rows = transfer.dataset()
        self.assertEqual(len(transfer_rows), 40)
        previous = {label for r in rows + audit.pilot.dataset() for label in r['labels']}
        self.assertTrue(previous.isdisjoint(transfer.LABELS))
        with self.assertRaises(ValueError):
            pooling.fit(transfer_rows[:2], torch.eye(2))
        with self.assertRaises(ValueError):
            audit.fit(rows[48:50], torch.ones(2, 5, 2), 'paired')

    def test_pair_metrics_catch_constant_direction_and_reversed_actions(self):
        rows = transfer.dataset()[:4]
        result = audit.pairs(rows, rows)['explicit']
        self.assertEqual(result, dict(n=2, direction=2, both=2, order=2, all_four=1))
        fixed = [dict(r, layout='row') for r in rows]
        self.assertEqual(audit.pairs(rows, fixed)['explicit']['direction'], 0)
        wrong = [dict(r, selected=rows[0]['selected']) for r in rows]
        counts = audit.pairs(rows, wrong)['explicit']
        self.assertEqual((counts['direction'], counts['both'], counts['order']), (2, 1, 0))
        with self.assertRaises(ValueError):
            audit.pairs(wrong, rows)

    def test_train_only_with_matching_control_pairs(self):
        rows = audit.capture.dataset()[:2]
        x = torch.zeros(2, 5, 3)
        x[0, 0, 0] = 1
        for method in ('mean', 'ridge', 'paired'):
            head = audit.fit(rows, x, method)
            for row, features in zip(rows, x, strict=True):
                predicted = audit.apply_direction(dict(row, layout='row'), features, head)
                self.assertEqual(predicted['layout'], row['layout'])
        rows[0]['selected'].reverse()
        with self.assertRaises(ValueError):
            audit.fit(rows, x, 'mean')

    def test_pooling_excludes_padding(self):
        states = torch.tensor([[[1.], [4.], [80.]], [[1.], [80.], [80.]]])
        mask = torch.tensor([[True, True, False], [True, False, False]])
        vectors = pooling.pool(states, mask)
        self.assertEqual(vectors['mean'].tolist(), [[2.5], [1.]])
        self.assertEqual(vectors['weighted'].tolist(), [[3.], [1.]])
        with self.assertRaises(ValueError):
            pooling.pool(states, torch.zeros_like(mask))
        states[0, 0] = float('nan')
        with self.assertRaises(ValueError):
            pooling.pool(states, mask)

    def test_text_ties_and_regressions(self):
        head = dict(weight=torch.ones(2, dtype=torch.double), bias=0.)
        x = torch.zeros(1, 2)
        text = dict(layout='text', selected=[], slots=[None, None])
        self.assertEqual(audit.apply_direction(text, x, head), text)
        row = dict(layout='row', selected=['a', 'b'], slots=['a', 'b'], split='case')
        tied = audit.apply_direction(row, x, head)
        self.assertIsNone(tied['layout'])
        self.assertIsNone(tied['selected'])
        self.assertEqual(audit.summarize([row], [tied], [row])['case']['lost'], [0])
        with self.assertRaises(ValueError):
            audit.summarize([row], [text], [row])
        with self.assertRaises(ValueError):
            audit.apply_direction(row, x.fill_(float('inf')), head)
