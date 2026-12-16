from copy import deepcopy
import unittest
from unittest.mock import Mock

from scripts.history_boundary_audit import audit, classify_text, truncation_stage


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.tok = Mock()
        self.tok.token_to_id.return_value = 1
        self.tok.encode.return_value.ids = [2]
        self.tok.decode.side_effect = lambda ids, **kw: ''.join(
            {1: '</think>', 2: '茶', 3: ' '}.get(i, '?') for i in ids)
        self.data = dict(reverse=False, limit=96, rows=[
            dict(question=str(i), mode='past' if i < 2 else 'current', expected=0, arm=arm,
                 tokens=[1, 2, 0], steps=3, status='茶')
            for i in range(4) for arm in ('baseline', 'history', 'other', 'off')])

    def test_aggregate(self):
        self.data['rows'][0].update(tokens=[3]*96, steps=96, status='truncated')
        result = audit(self.data, self.tok, 0)
        self.assertFalse(result['paired'])
        self.assertEqual(result['distinct_reported_correct'], 1)
        self.assertEqual(result['groups']['past:on:茶'], {
            'n': 6, 'boundary_first': 5, 'reported_correct': 5, 'truncated:no_boundary': 1})
        self.assertEqual(result['groups']['current:off:茶']['n'], 2)

    def test_stops(self):
        for ids, stage in [([2], 'no_boundary'), ([1, 3], 'no_body'),
                           ([1, 2], 'body_started'), ([1, 2, 1], 'multiple_boundaries')]:
            self.assertEqual(truncation_stage(self.tok, ids), stage)
        self.assertEqual(classify_text('茶</think>不清楚', '谁喜欢喝什么？'), 'ambiguous')

    def test_invalid(self):
        for change in (dict(tokens=[1, 2, 3]), dict(tokens=[0, 2, 0]), dict(steps=4),
                       dict(status='水'), dict(status='truncated'), dict(expected=-1),
                       dict(arm='other'), dict(question='extra'), dict(mode='current')):
            with self.subTest(change=change), self.assertRaises(ValueError):
                data = deepcopy(self.data)
                data['rows'][0].update(change)
                audit(data, self.tok, 0)
        self.data['rows'].pop()
        with self.assertRaises(ValueError):
            audit(self.data, self.tok, 0)
