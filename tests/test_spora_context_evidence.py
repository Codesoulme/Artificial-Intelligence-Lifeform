from datetime import date
import unittest

import torch

from spora import research_context_evidence as probe


class ContextEvidenceTests(unittest.TestCase):
    scope = ('Kim', 'occupation', 'a', 'b')
    early, middle, late, end = (date(2025, 5, d) for d in (1, 5, 8, 10))

    def test_same_visible_prefix_different_future(self):
        for text in ['renewal', 'transfer']:
            stream = [probe.Note(self.scope, self.early, self.late, text)]
            self.assertEqual(probe.visible(self.scope, stream, as_of=self.early, known_by=self.middle), ())
            self.assertEqual(probe.visible(self.scope, stream, as_of=self.early, known_by=self.late), (text,))

    def test_replacement_withdrawal_and_unrelated_evidence(self):
        stream = [probe.Note(self.scope, self.early, self.middle, 'old'),
                  probe.Note(self.scope, self.early, self.late, 'edited', self.end),
                  probe.Note(('Lin', *self.scope[1:]), self.early, self.middle, 'unrelated'),
                  probe.Note((*self.scope[:3], 'c'), self.early, self.middle, 'other version')]
        for day, expected in [(self.middle, ('old',)), (self.late, ('edited',)), (self.end, ())]:
            self.assertEqual(probe.visible(self.scope, stream, as_of=self.early, known_by=day), expected)

    def test_backfill_uses_effective_order(self):
        notes = [probe.Note(self.scope, self.middle, self.middle, 'later'),
                 probe.Note(self.scope, self.early, self.late, 'earlier')]
        self.assertEqual(probe.visible(self.scope, notes, as_of=self.early, known_by=self.end), ('earlier',))
        self.assertEqual(probe.visible(self.scope, notes, as_of=self.end, known_by=self.end), ('earlier', 'later'))
        with self.assertRaises(ValueError):
            probe.Note(self.scope, self.middle, self.early, 'bad clock')

    def test_rotated_codes_are_balanced(self):
        for style in (0, 1):
            views = list(probe.questions(self.scope, ('note',), style))
            for text, order in views:
                self.assertEqual(text.count('note'), 1)
                self.assertEqual(sorted(order), [0, 1, 2])
            for col in zip(*(order for _, order in views)):
                self.assertEqual(sorted(col), [0, 1, 2])

    def test_shift_cancels_shared_content_and_no_evidence_has_no_vote(self):
        head = probe.fit(torch.eye(3), probe.LABELS)
        for i, label in enumerate(probe.LABELS):
            x = torch.eye(3)[i]
            vote = probe.predict(head, probe.shift(x + 5, torch.full_like(x, 5)), x)
            self.assertEqual(set(vote.values()), {label})
        vote = probe.predict(head, torch.zeros(3), torch.tensor([0., 1., 0.]))
        self.assertEqual(vote, {'native': 'change', 'learned': 'uncertain', 'nearest': 'uncertain'})
        with self.assertRaises(ValueError):
            probe.fit(torch.eye(2), probe.LABELS[:2])

    def test_pair_and_missing_evidence_cannot_substitute_for_each_other(self):
        right = {k:k for k in probe.LABELS}
        scores = probe.metrics([right, dict(right, uncertain='change'), dict.fromkeys(right, 'uncertain')])
        self.assertEqual((scores['both'], scores['complete'], scores['deferred_unknown']), (2, 1, 2))
        self.assertEqual((scores['missed'], scores['unsupported_write'], scores['deferred_known']), (1, 1, 2))
        with self.assertRaises(ValueError):
            probe.metrics([{'change':'change'}])
