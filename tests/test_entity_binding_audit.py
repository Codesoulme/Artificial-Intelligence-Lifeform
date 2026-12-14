import unittest

from scripts.deepseek_spora_entity_binding_audit import tokens_overlapping


class EntityBindingAuditTests(unittest.TestCase):
    def test_overlap_uses_character_intersection(self):
        offsets = [(0, 1), (1, 3), (3, 4), (4, 6)]
        self.assertEqual(tokens_overlapping(offsets, 1, 3), [1])
        self.assertEqual(tokens_overlapping(offsets, 2, 4), [1, 2])
        self.assertEqual(tokens_overlapping(offsets, 6, 7), [])


if __name__ == '__main__':
    unittest.main()
