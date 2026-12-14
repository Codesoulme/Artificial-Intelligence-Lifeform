import unittest

from scripts import audit_spora_ui_feedback as audit
from scripts.verify_spora_ui_feedback import verify_scores


class ReadoutTests(unittest.TestCase):
    def test_training_examples_exclude_test_requests(self):
        rows = audit.probe.dataset()
        self.assertEqual(sum(r['split'] == 'train' for r in rows), 32)
        self.assertEqual(len({audit.probe.normalize(r['question']) for r in rows}), len(rows))
        changed = audit.feedback(rows, audit.CORRECTIONS)
        self.assertEqual(sum(r['split'] == 'train' for r in changed), 36)
        self.assertEqual(audit.feedback(rows, ()), rows)
        self.assertEqual(sum(r['split'] == 'train' for r in rows), 32)

    def test_feedback_cannot_reference_held_out_or_duplicate_requests(self):
        rows = audit.probe.dataset()
        for active in [('mic-2',), ('edit-1', 'edit-1')]:
            with self.assertRaises(ValueError):
                audit.feedback(rows, active)
        with self.assertRaises(ValueError):
            audit.feedback([], ('edit-1',))

    def test_expected_choice_is_not_injected_into_input(self):
        row = audit.probe.dataset()[0]
        other = dict(row, expected=row['buttons'][1])
        self.assertEqual(list(audit.probe.prompts(row)), list(audit.probe.prompts(other)))

    def test_recount_detects_changed_choice_and_nonfinite_score(self):
        row = audit.probe.dataset()[0]
        prediction = audit.probe.decision(row['buttons'], 1, -1)
        verify_scores([row], [prediction])
        for bad in (dict(prediction, action_score=float('nan')), dict(prediction, choice='文字')):
            with self.assertRaises(ValueError):
                verify_scores([row], [bad])

    def test_tied_button_scores_do_not_favor_first(self):
        prediction = audit.probe.decision(['a', 'b'], 1, 0)
        self.assertIsNone(prediction['choice'])

    def test_eval_labels_do_not_affect_fit_or_swapped_order(self):
        import torch
        rows = audit.probe.dataset()
        vectors = torch.randn(len(rows), 3, 12, generator=torch.Generator().manual_seed(53))
        original = audit.probe.predict(vectors, rows)
        changed = [dict(r, expected='unused') if r['split'] != 'train' else r for r in rows]
        self.assertEqual(original, audit.probe.predict(vectors, changed))
        swapped = [dict(r, buttons=r['buttons'][::-1]) for r in rows]
        revised = audit.probe.predict(vectors[:, [0, 2, 1]], swapped)
        self.assertEqual([p['choice'] for p in original], [p['choice'] for p in revised])

    def test_neutral_subtraction_preserves_text_decision_input(self):
        import torch
        rows = audit.probe.dataset()[:1]
        vectors = torch.ones(1, 3, 4)
        result = audit.subtract_prior(rows, vectors, {tuple(rows[0]['buttons']): vectors[0]})
        self.assertTrue(result[:, 0].eq(1).all())
        self.assertTrue(result[:, 1:].eq(0).all())
        self.assertTrue(vectors.eq(1).all())
