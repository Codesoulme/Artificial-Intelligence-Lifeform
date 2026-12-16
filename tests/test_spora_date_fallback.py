import unittest

from scripts import probe_spora_date_fallback as study


class DateFallbackTests(unittest.TestCase):
    def test_fallback_only_when_actionable_would_become_conflicted(self):
        roles = study.trial.ROLES
        for intent in range(3):
            valid = [roles[:2], (roles[2],), (roles[3],)][intent]
            for old in roles:
                for new in roles:
                    expected = old if old in valid and new not in valid else new
                    self.assertEqual(study.fallback([old], [new], [intent]), [expected])

    def test_two_valid_orders_can_still_switch_incorrectly(self):
        self.assertEqual(study.fallback([[0, 1]], [[1, 0]], [0]), [[1, 0]])
        with self.assertRaises(ValueError):
            study.fallback([[0, 1]], [], [0])

    def test_agreeing_heads_can_use_future_ticket_revisions(self):
        # Replay the recorded decisions, not a live classifier or an oracle gate.
        _, text, target, intent, *_ = study.fresh()[16]
        self.assertIn('检票底单', text)
        self.assertEqual((target, intent), ((0, 1), 0))
        current, changed_after_initial, changed_all = study.study.histories()
        predicted = study.fallback([(1, 1)], [(1, 1)], [1])[0]
        before, after = list(study.study.checks(target))[:2]
        for (dates, expected, early), altered in zip((before, after), (changed_all, changed_after_initial)):
            self.assertTrue(early)
            for book in (current, altered):
                self.assertEqual(study.trial.evidence(book, dates, target, intent), expected)
            self.assertNotEqual(study.trial.evidence(current, dates, predicted, 1),
                                study.trial.evidence(altered, dates, predicted, 1))

    def test_dual_control_needs_no_date_label(self):
        rows = [[0, 0], [1, 0], [0, 1], [1, 1]]
        preds = dict.fromkeys(('parent', 'nearest', 'local', 'refit'), rows)
        result = study.controls(preds, [0, 0, 1, 2])
        self.assertEqual(result['dual'], [[0, 0], [1, 0], [1, 1], [0, 0]])
        self.assertEqual(result['parent'], rows)

    def test_paired_input_and_full_score_oracle(self):
        rows = study.fresh()
        for a, b in zip(rows[:32], rows[32:], strict=True):
            self.assertEqual(a[1], b[1].replace('，', ''))
            self.assertEqual(a[2:4], b[2:4])
        roles = [r[2] for r in rows]
        predictions = dict.fromkeys(('nearest', 'refit', 'local', 'parent'), roles)
        for group in study.measure(rows, predictions, [r[3] for r in rows]).values():
            self.assertEqual(group['pairs']['correct'], 32)
            self.assertEqual(group['calendar']['paired']['groups'], 8)
            self.assertEqual(group['old']['total'], 0)
