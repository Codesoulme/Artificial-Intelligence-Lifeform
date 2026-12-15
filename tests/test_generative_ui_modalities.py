import unittest

import torch

from scripts import audit_spora_ui_sentence_modes as sentence
from spora.research_ui_effects import EffectIndex


audit = sentence.audit
capture = audit.capture


class ModalityTests(unittest.TestCase):
    def test_decoding_and_training_boundaries(self):
        rows = capture.dataset()
        for method in ('joint', 'separate'):
            w, b = audit.train(rows[:3], torch.eye(3), method)
            self.assertEqual(tuple(audit.decode(s) for s in w + b), capture.MODES)
            with self.assertRaises(ValueError):
                audit.train(rows[-3:], torch.eye(3), method)
        for s in ([1, 1, 0], [0, 1], [-1, -1]):
            self.assertIsNone(audit.decode(torch.tensor(s)))
        with self.assertRaises(ValueError):
            audit.decode(torch.tensor([float('nan'), 1.]))

    def test_structural_scores_require_matching_order(self):
        rows = capture.dataset()[-3:]
        choices = [dict(r) for r in rows]
        choices[-1]['selected'] = choices[-1]['selected'][::-1]
        metrics = audit.score(rows, choices)['natural']
        self.assertEqual((metrics['triads'], metrics['full_triads']), (1, 0))
        with self.assertRaises(ValueError):
            audit.score(rows[::-1], choices)
        with self.assertRaises(ValueError):
            audit.score(rows, choices[:2])

    def test_click_only_correct_ui_and_preserve_text(self):
        effects = {cat: dict(effects=EffectIndex(cat, entries)) for cat, entries in (
            ('sort-v1', (('option-1', 'ascending'), ('option-0', 'descending'))),
            ('filter-v1', (('option-1', 'positive'), ('option-0', 'negative'))),
        )}
        rows = capture.dataset()[-3:]
        self.assertEqual(audit.check_actions(rows, rows, effects), 4)
        controls = rows[1]
        text = audit.decide('text', controls['selected'], None, None)
        self.assertEqual(text['selected'], [])
        self.assertEqual(audit.check_actions([controls], [text], effects), 0)
        bad = dict(controls, selected=controls['selected'][::-1])
        self.assertEqual(audit.check_actions([controls], [bad], effects), 0)

    def test_position_control_preserves_sentences_and_targets(self):
        rows = capture.dataset()
        held = [r for r in rows if r['split'] != 'train']
        self.assertEqual(len(held), 96)
        for row in held:
            other = sentence.position.reverse(row)
            self.assertCountEqual(sentence.sentences(row['question']), sentence.sentences(other['question']))
            self.assertEqual(row['mode'], other['mode'])
        with self.assertRaises(ValueError):
            sentence.position.reverse(rows[0])

    def test_permutation_invariance_loses_changed_intent(self):
        groups = {}
        for r in sentence.corrections():
            key = tuple(sorted(sentence.sentences(r['question'])))
            groups.setdefault(key, set()).add(r['mode'])
        self.assertEqual(len(groups), 6)
        self.assertTrue(all(len(modes) == 2 for modes in groups.values()))
