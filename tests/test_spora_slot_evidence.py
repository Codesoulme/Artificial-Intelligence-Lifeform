import unittest

from scripts import probe_spora_slot_evidence as probe


class SlotEvidenceTests(unittest.TestCase):
    def test_labels_follow_written_fields_after_both_name_orders(self):
        rows = list(probe.cases())
        self.assertEqual(len(set(text for _, _, text, _ in rows)), 288)
        for mode, index, text, expected in rows:
            intro, fields, question = text.split('。')
            names = [c for c in intro if c in '甲乙']
            self.assertEqual(set(names), set('甲乙'))
            key = '保管者' if '谁保管了' in question else question[-4:-1]
            self.assertEqual(key, probe.ROLES[index])
            value = dict(pair.split('：') for pair in fields.split('，'))[key]
            if mode == 'relative':
                value = {'前者': names[0], '后者': names[1]}.get(value, value)
            self.assertEqual(expected, {'甲': 0, '乙': 1, '未注明': 2}[value])

    def test_constant_question_equal_character_multiset_and_balanced_targets(self):
        rows = list(probe.cases())
        for i in range(0, len(rows), 6):
            group = rows[i:i+6]
            self.assertEqual(len({r[2].split('问题：')[1] for r in group}), 1)
            self.assertEqual(len({tuple(sorted(r[2])) for r in group}), 1)
            self.assertEqual(sorted(r[3] for r in group), [0, 0, 1, 1, 2, 2])

    def test_perfect_sufficiency_does_not_imply_correct_name(self):
        gold = probe.torch.tensor([[0, 1, 2, 2, 1, 0]])
        pred = probe.torch.tensor([[1, 0, 2, 2, 0, 1]])
        result = probe.metrics(gold, pred)
        self.assertEqual((result['wrong_name'], result['sufficiency'], result['complete']), (4, 1, 0))
        constant = probe.metrics(gold, gold.new_full(gold.shape, 2))
        self.assertEqual((constant['unchanged'], constant['missed'], constant['sufficiency']), (1, 4, 0))

    def test_incomplete_and_skewed_groups_are_invalid(self):
        for shape in [(1, 5), (1, 6)]:
            gold = probe.torch.zeros(shape, dtype=probe.torch.long)
            with self.assertRaises(ValueError):
                probe.metrics(gold, gold)
