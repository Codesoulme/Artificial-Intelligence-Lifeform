from datetime import date
import unittest

import torch

from spora import research_evidence_owner as owner
from spora.research_context_evidence import Note


class OwnerTests(unittest.TestCase):
    roster = ('陈闻', '顾姿', '闻韵')
    a, b, c, d = [date(2026, 2, n) for n in (1, 2, 3, 4)]

    def note(self, text, effective, observed, source='letter', withdrawn=None):
        return Note(('meeting', 'work', source, 'round'), effective, observed, text, withdrawn)

    def lookup(self, notes, name='陈闻', *, known=None, as_of=None):
        return owner.current_evidence(notes, self.roster, name, as_of=as_of or self.d,
                                      known_by=known or self.d, role=lambda _:2)

    def test_mask_reuses_same_question_under_name_swap(self):
        text = '顾姿介绍陈闻：调任。陈闻介绍顾姿：原岗。'
        parts = owner.split(text, self.roster)
        self.assertEqual([p.masked for p in parts], ['甲介绍乙'] * 2)
        self.assertEqual([text[p.start:p.stop] for p in parts], ['顾姿介绍陈闻：调任。', '陈闻介绍顾姿：原岗。'])
        self.assertEqual(owner.owners(parts, 'learned', lambda _:1), ('陈闻', '顾姿'))
        self.assertEqual(owner.owners(parts, 'single', None), (None, None))

    def test_no_role_by_elimination(self):
        parts = owner.split('陈闻：调任。顾姿或闻韵：留任。', self.roster)
        ids = owner.owners(parts, 'learned', lambda _:2)
        self.assertEqual(ids, ('陈闻', None))
        self.assertIsNone(owner.choose(ids, '顾姿'))
        self.assertIsNone(owner.choose(('顾姿', '顾姿'), '顾姿'))
        self.assertIsNone(owner.choose(ids, '闻韵'))

    def test_ambiguous_or_missing_attribution_does_not_get_a_slot(self):
        for text, roster in [('陈闻：迁出。', ('陈闻', '闻')), ('陈闻迁出。', self.roster),
                             ('顾姿：。', self.roster), ('顾姿：迁出。', ('顾姿', '顾姿'))]:
            with self.assertRaises(ValueError):
                owner.split(text, roster)
        self.assertIsNone(self.lookup([self.note('有人：换工作。', self.a, self.a)]))
        self.assertIsNone(self.lookup([self.note('陈闻：原岗。陈闻和顾姿：调任。', self.a, self.a)]))

    def test_other_document_same_day_not_overwritten(self):
        stream = [self.note('陈闻：调任。', self.a, self.b),
                  self.note('顾姿：原岗。', self.a, self.c, 'call')]
        self.assertEqual(self.lookup(stream)[1].body, '调任。')
        self.assertEqual(self.lookup(stream, '顾姿')[1].body, '原岗。')
        stream.append(self.note('陈闻：留任。', self.a, self.d, 'meeting'))
        self.assertIsNone(self.lookup(stream))

    def test_supersession_then_withdrawal_never_revives_same_day(self):
        stream = [self.note('陈闻：调任。', self.a, self.b),
                  self.note('陈闻：原岗。', self.a, self.c, withdrawn=self.d)]
        self.assertIsNone(self.lookup(stream, known=self.a))
        self.assertEqual(self.lookup(stream, known=self.b)[1].body, '调任。')
        self.assertEqual(self.lookup(stream, known=self.c)[1].body, '原岗。')
        self.assertIsNone(self.lookup(stream))

    def test_backfill_does_not_replace_newer_event(self):
        stream = [self.note('陈闻：调任。', self.b, self.b), self.note('陈闻：原岗。', self.a, self.c),
                  self.note('顾姿：离职。', self.d, self.d)]
        self.assertIsNone(self.lookup(stream, as_of=self.a, known=self.b))
        self.assertEqual(self.lookup(stream, as_of=self.a)[0], 1)
        self.assertEqual(self.lookup(stream)[0], 0)

    def test_role_fit_requires_unknown_examples(self):
        self.assertTrue(torch.equal(owner.fit_roles(torch.eye(3), [1, 0, 2]).argmax(1), torch.tensor([1,0,2])))
        with self.assertRaises(ValueError):
            owner.fit_roles(torch.eye(2), [0,1])
