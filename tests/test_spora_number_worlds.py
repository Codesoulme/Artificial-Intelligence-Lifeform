import unittest
from unittest.mock import patch

from scripts import audit_spora_number_worlds as study
from tests.test_spora_number_oracle import Tok


class NumberWorldsTests(unittest.TestCase):
    def test_witnesses_distinguish_a_sum_from_a_difference(self):
        worlds = ((7, 1), (3, 6))
        self.assertEqual(study.possible('total', worlds, None), {8, 9})
        self.assertEqual(study.possible('gap', worlds, None), {6, 3})
        self.assertEqual(study.possible('gap', worlds, (3, 6)), {3})
        self.assertEqual(study.possible('total', worlds, (2, 3)), set())
        for bad in ((), ((0, 1), (3, 6)), ((True, 2), (3, 6)), ((3,), (4, 1))):
            with self.assertRaises(ValueError):
                study.possible('gap', bad, None)
        with self.assertRaises(ValueError):
            study.possible('subtract', worlds, None)

    def test_degenerate_and_distractor_answers_are_rejected(self):
        for worlds in (((3, 2), (4, 1)), ((3, 2), (2, 3)), ((3, 2), (5, 4))):
            with self.assertRaisesRegex(ValueError, 'separate'):
                study.pair('窗帘', '幅', '款号', (7, 2), 'total', worlds, 0)
        with self.assertRaisesRegex(ValueError, 'selection'):
            study.pair(*study.CASES[0][:-1], -1)

    def test_counting_changes_only_the_observation_not_the_examples(self):
        for case in study.CASES:
            _, unit, field, _, _, worlds, actual = case
            texts, labels = study.pair(*case)
            self.assertEqual(set(texts), set(study.ARMS))
            x, y = worlds[actual]
            extra = f'实际清点记录：昨天领走{x}{unit}，今天领走{y}{unit}。'
            for suffix in ('', '_examples'):
                full = texts['counted'+suffix]
                self.assertEqual(full.count(extra), 1)
                self.assertEqual(full.replace(extra, ''), texts['missing'+suffix])
            self.assertEqual(texts['legacy'], texts['missing']+study.prior.NOTES[0 if field else 2])
            swapped, other = study.pair(*case[:-1], 1-actual)
            for name in ('missing', 'missing_examples', 'legacy'):
                self.assertEqual(texts[name], swapped[name])
            self.assertNotEqual(labels['counted'], other['counted'])
            self.assertEqual(set(labels['witnesses']), {labels['counted'], other['counted']})

    def test_prompt_encoder_only_receives_the_planned_text(self):
        with patch.object(study.prior, 'prompts', side_effect=lambda tok, prompts: prompts):
            bound, inputs = study.prepare(None)
            for i, case in enumerate(study.CASES):
                texts, label = study.pair(*case)
                self.assertEqual({name: rows[i] for name, rows in inputs.items()}, texts)
                self.assertEqual(bound['labels'][i], label)
            self.assertTrue(bound['synthetic'])
            self.assertFalse(bound['publishable'])
            with patch.object(study, 'CASES', study.CASES[:-1]+study.CASES[:1]):
                with self.assertRaisesRegex(ValueError, 'Unbalanced'):
                    study.prepare(None)

    def test_incomplete_or_ambiguous_output_is_visible(self):
        seqs = [[3, 2, 4, 9], [3]*512, [3, 2, 4, 2, 9], [2, 4, 9]]*2
        summary = study.inspect(Tok(), seqs)
        self.assertEqual([row['status'] for row in summary[:4]],
                         ['observed', 'unclosed', 'ambiguous', 'empty'])
        self.assertFalse(summary[1]['ended'])
        self.assertFalse(summary[2]['body'])
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            study.inspect(Tok(), seqs[:-1])
        for bad in ([], [3, 2, 4], [3, 9, 9], [True, 9], [10, 9], [3]*513):
            with self.assertRaisesRegex(ValueError, 'Invalid'):
                study.inspect(Tok(), [bad]+seqs[1:])

    def test_fixed_vocabulary_is_measured_once_per_batch(self):
        class Measured(Tok):
            calls = 0

            def __len__(self):
                self.calls += 1
                return super().__len__()

        tok = Measured()
        sequences = [[3, 2, 4, 9]]*8
        self.assertEqual(study.inspect(tok, sequences), study.inspect(Tok(), sequences))
        self.assertEqual(tok.calls, 1)

    def test_legacy_source_is_only_valid_for_its_pinned_result(self):
        bound = dict(script='current', inputs='inputs')
        obj = dict(bindings=dict(bound, script=study.V1_SCRIPT), files=dict.fromkeys(study.ARMS))
        study.check_design(obj, bound, study.V1_RESULT)
        with self.assertRaisesRegex(ValueError, 'design'):
            study.check_design(obj, bound, 'new')
        for key in ('script', 'inputs'):
            changed = dict(obj, bindings={**obj['bindings'], key: 'other'})
            with self.assertRaisesRegex(ValueError, 'design'):
                study.check_design(changed, bound, study.V1_RESULT)
        study.check_design(dict(obj, bindings=bound), bound, 'new')
