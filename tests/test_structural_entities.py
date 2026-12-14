import unittest

from spora.structural_entities import (
    ALIAS_PAIRS,
    ALIASES,
    ENTITY_SURFACES,
    KEYS,
    NAMES,
    UNKNOWN,
    known_entity_in_question,
)


class StructuralEntityTests(unittest.TestCase):
    def test_registry_has_unique_surfaces_and_keys(self):
        self.assertEqual(len(NAMES), len(KEYS))
        self.assertEqual(len(set(KEYS)), len(KEYS))
        self.assertEqual(len(set(ENTITY_SURFACES)), len(ENTITY_SURFACES))
        self.assertEqual(
            set(ENTITY_SURFACES),
            set(NAMES)
            | {
                alias
                for aliases in ALIASES.values()
                for alias in aliases
            },
        )
        self.assertFalse(set(ENTITY_SURFACES) & set(UNKNOWN))
        self.assertEqual(len(ALIAS_PAIRS), sum(map(len, ALIASES.values())))

    def test_gate_accepts_canonical_names_and_aliases(self):
        for question in (
            '小林现在记录的饮品是什么？',
            'Xiaolin现在记录的饮品是什么？',
            'Xiao Lin此刻记录了什么饮品？',
            '小林同学现在喝什么？',
        ):
            with self.subTest(question=question):
                self.assertTrue(
                    known_entity_in_question(question, ENTITY_SURFACES)
                )

    def test_gate_rejects_relations_and_longer_ascii_mentions(self):
        for question in (
            '小林的朋友现在喝什么？',
            "Xiaolin's friend now drinks what?",
            'Xiaolinger现在喝什么？',
            '小琳现在喝什么？',
        ):
            with self.subTest(question=question):
                self.assertFalse(
                    known_entity_in_question(question, ENTITY_SURFACES)
                )


if __name__ == '__main__':
    unittest.main()
