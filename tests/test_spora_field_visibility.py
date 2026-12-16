import unittest

import torch

from scripts import probe_spora_field_visibility as probe


class FieldVisibilityTests(unittest.TestCase):
    def test_only_fully_unspecified_inputs_are_shared(self):
        rows = list(probe.cases())
        texts, order = probe.unique_inputs(rows)
        self.assertEqual(len(texts), 636)
        self.assertEqual([texts[i] for i in order], rows)
        rows[1] = rows[0]
        with self.assertRaises(ValueError):
            probe.unique_inputs(rows)

    def test_span_matches_asked_role_for_every_row(self):
        for text in probe.cases():
            offsets = [(i, i+1) for i in range(len(text))]
            left, right = probe.locate(text, offsets)
            _, fields, question = text.split('。')
            role = question.split('的')[-1][:-1]
            expected = dict(pair.split('：') for pair in fields.split('，'))[role]
            self.assertTrue(text[:left].endswith(role))
            self.assertEqual(text[left+1:right], expected)

    def test_reject_merged_delimiter_gap_and_ambiguous_key(self):
        text = list(probe.cases())[-1]
        offsets = [(i, i+1) for i in range(len(text))]
        left, _ = probe.locate(text, offsets)
        for bad in (offsets[:left]+[(left, left+2)]+offsets[left+2:],
                    offsets[:left+2]+offsets[left+3:]):
            with self.assertRaises(ValueError):
                probe.locate(text, bad)
        with self.assertRaises(ValueError):
            probe.locate(text.replace('登记者', '保管者'), offsets)

    def test_word_and_referent_have_opposite_predictions_after_swap(self):
        # Construct both signatures from literal text independently of grid axes.
        vectors = []
        for text in probe.cases():
            intro, fields, question = text.split('。')
            role = question[-4:-1]
            value = dict(pair.split('：') for pair in fields.split('，'))[role]
            word = {'甲': 0, '乙': 1, '前者': 0, '后者': 1, '未注明': 2}[value]
            person = 1-word if value in ('前者', '后者') and '乙和甲' in intro else word
            vectors.append([0, word, person, word, person])
        summary = probe.evaluate(torch.nn.functional.one_hot(torch.tensor(vectors)).float())
        for mode, group in summary.items():
            for views in group.values():
                self.assertEqual(views['colon']['fixed']['ties'], 108)
                self.assertEqual(views['colon']['equal_pair'], 36)
                lexical, referent = views['mean'], views['last']
                self.assertEqual(lexical['fixed']['complete'], 36)
                self.assertEqual(lexical['swapped']['same_word'], 72)
                self.assertEqual(lexical['swapped']['unknown'], 36)
                self.assertEqual(lexical['swapped']['same_person'], 0 if mode == 'relative' else 72)
                self.assertEqual(referent['swapped']['complete'], 36)
                self.assertEqual(referent['swapped']['same_word'], 0 if mode == 'relative' else 72)

    def test_asymmetric_nearest_neighbors_use_query_rows(self):
        refs = torch.eye(3)
        queries = torch.nn.functional.normalize(torch.tensor([[4., 3., 0.], [4., 2., 0.], [0., 0., 1.]]))
        # Row maxima are [0, 0, 2]. Column maxima would yield [1, 0, 2].
        result = probe.compare(queries, refs, relative=True)
        self.assertEqual(result, dict(total=3, ties=0, same_word=1, same_person=1, unknown=1, complete=0))

    def test_invalid_feature_inputs(self):
        for value in (torch.ones(647, 5, 1), torch.zeros(648, 5, 1), torch.full((648, 5, 1), float('nan'))):
            with self.assertRaises(ValueError):
                probe.evaluate(value)
