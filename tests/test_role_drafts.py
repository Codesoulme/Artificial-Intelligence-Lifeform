import unittest

import torch

from spora.research_role_drafts import RoleDraftBook
from spora.research_ttt_ntp import LowRankFastWeight


class RoleDraftTests(unittest.TestCase):
    def setUp(self):
        self.book = RoleDraftBook()
        keys = torch.eye(2)
        self.old, self.new, self.last = (LowRankFastWeight(keys, keys * i) for i in (1, 2, 3))

    def _register(self):
        draft = self.book.begin(('抄谱', '排练'))
        ready = self.book.stage(draft.handle, {'抄谱': self.old, '排练': self.old})
        self.book.confirm(ready.handle)

    def test_full_confirmation_requires_every_role(self):
        self._register()
        previous = self.book.confirmed
        draft = self.book.begin(('抄谱', '排练'))
        buffered = self.book.stage(draft.handle, {'排练': self.new})
        self.assertEqual(buffered.missing, ('抄谱',))
        self.assertEqual(self.book.confirm(buffered.handle), ())
        self.assertIs(self.book.confirmed, previous)
        self.assertIs(self.book.pending, buffered)
        ready = self.book.stage(buffered.handle, {'抄谱': self.last})
        self.assertIs(self.book.confirmed, previous)
        self.assertEqual(self.book.confirm(ready.handle), ('抄谱', '排练'))
        self.assertIs(dict(self.book.confirmed.entries)['抄谱'], self.last)
        self.assertIs(dict(self.book.confirmed.entries)['排练'], self.new)
        self.assertIsNone(self.book.pending)

    def test_superseded_retracted_and_other_session_handles_cannot_commit(self):
        draft = self.book.begin(('抄谱', '排练'))
        current = self.book.stage(draft.handle, {'抄谱': self.new})
        with self.assertRaises(ValueError):
            self.book.confirm(draft.handle, one_role='抄谱')
        foreign = RoleDraftBook().begin(('抄谱', '排练'))
        with self.assertRaises(ValueError):
            self.book.confirm(foreign.handle, one_role='抄谱')
        self.book.retract(current.handle)
        with self.assertRaises(ValueError):
            self.book.confirm(current.handle, one_role='抄谱')
        self.assertFalse(self.book.confirmed.entries)

    def test_explicit_single_commit_keeps_other_value_and_pending_edit(self):
        self._register()
        draft = self.book.begin(('抄谱', '排练'))
        buffered = self.book.stage(draft.handle, {'抄谱': self.new, '排练': self.last})
        self.assertEqual(self.book.confirm(buffered.handle, one_role='抄谱'), ('抄谱',))
        self.assertIs(dict(self.book.confirmed.entries)['排练'], self.old)
        self.assertIs(dict(self.book.pending.changes.entries)['排练'], self.last)
        self.assertEqual(self.book.pending.required, ('排练',))
        self.book.retract(self.book.pending.handle)
        self.assertIs(dict(self.book.confirmed.entries)['抄谱'], self.new)
        self.assertIs(dict(self.book.confirmed.entries)['排练'], self.old)

    def test_unknown_role_cannot_change_draft_or_confirmed_state(self):
        draft = self.book.begin(('抄谱', '排练'))
        confirmed = self.book.confirmed
        with self.assertRaises(ValueError):
            self.book.stage(draft.handle, {'演出': self.new})
        with self.assertRaises(ValueError):
            self.book.confirm(draft.handle, one_role='演出')
        self.assertIs(self.book.pending, draft)
        self.assertIs(self.book.confirmed, confirmed)
