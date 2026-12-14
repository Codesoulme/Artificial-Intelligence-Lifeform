import unittest

import torch

from scripts import probe_spora_role_slots as probe
from spora import research_role_slots as study


class RoleSlotTests(unittest.TestCase):
    def test_composition_requires_four_finite_slots(self):
        x = torch.arange(16, dtype=torch.float32).reshape(2, 4, 2)
        self.assertEqual(study.compose(x).shape, (2, 8))
        with self.assertRaises(ValueError):
            study.compose(x[:, :3])
        with self.assertRaises(ValueError):
            study.compose(torch.full_like(x, float('nan')))

    def test_markers_are_in_source_order(self):
        text = '陈述：甲把钥匙交给了乙。问题：谁是钥匙的交出者？'
        positions = probe.markers(text, None)
        self.assertEqual([text[p] for p in positions[:2]], ['甲', '乙'])
        self.assertEqual(text[positions[2]-1:positions[2]+1], '钥匙')
        self.assertEqual(positions[3], len(text)-1)

    def test_marker_item_comes_from_question_not_a_closed_lexicon(self):
        text = '陈述：甲把陨石样本交给了乙。问题：谁是陨石样本的接收者？'
        positions = probe.markers(text, None)
        self.assertEqual(text[positions[2]-3:positions[2]+1], '陨石样本')
        with self.assertRaises(ValueError):
            probe.markers('陈述：甲把陨石样本交给了乙。问题：谁是玻璃样本的接收者？', None)

    def test_repeated_item_and_multi_action_are_rejected(self):
        with self.assertRaises(ValueError):
            probe.markers('陈述：甲把钥匙交给乙，乙又把钥匙交回甲。问题：谁是钥匙的交出者？', None)
        marked = probe.markers('陈述：甲把钥匙交给了乙，甲又把文件交给了乙。问题：谁是钥匙的交出者？', None)
        self.assertLess(marked[0], marked[1])

    def test_explicit_time_qualifier_selects_one_repeated_clause(self):
        statement = '甲把钥匙交给了乙，乙又把钥匙交回了甲。'
        self.assertIsNone(study.select_clause(statement, '钥匙', '谁是钥匙的交出者？'))
        first = study.select_clause(statement, '钥匙', '谁是钥匙的交出者？第一次')
        later = study.select_clause(statement, '钥匙', '谁是钥匙的交出者？后来')
        self.assertEqual(first[2], '甲把钥匙交给了乙')
        self.assertEqual(later[2], '乙又把钥匙交回了甲')
        marked = probe.markers('陈述：'+statement+'问题：谁是钥匙的交出者？第一次', None)
        self.assertLess(marked[0], marked[1])
        self.assertLess(marked[2], marked[3])

    def test_slot_probe_preserves_unknown_contract(self):
        semantic = __import__('spora.research_role_semantics', fromlist=['score'])
        rows = list(semantic.cases([{'item': '钥匙', 'verb': '交', 'label': 'keys'}], 'one'))
        pred = [r['label'] for r in rows]
        pred[0] = 2
        score = semantic.score([r['label'] for r in rows], pred, rows)
        self.assertEqual((score['unknown_correct'], score['unknown_invented']), (8, 0))
