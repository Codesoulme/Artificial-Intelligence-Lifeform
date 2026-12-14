import unittest

import torch

from scripts import audit_spora_scoped_alias as scope
from spora.research_edit_stream import EditStream
from spora.research_local_edits import ReviewedPair, edit_key, fit_local, local_read, reviewed_pairs
from spora.research_scoped_alias import ScopedAliasTrace


class LocalEdits(unittest.TestCase):
    def setUp(self):
        self.trace = ScopedAliasTrace()
        self.x, self.y = torch.eye(2)
        self.head = {'midpoint': torch.zeros(2), 'direction': self.x - self.y}
        self.heads = {name: self.head for name in ('residence', 'occupation')}
        self.alias = ['occupation', 'abc', 'abd', 'alias']
        self.change = ['occupation', 'xxr', 'xxt', 'change']
        self.observed = {}
        for key, row, x in [('a', self.alias, self.x), ('b', self.change, self.y)]:
            scope.teach(self.trace, key, row)
            self.observed[key + ':review'] = (*row[:3], x)

    def packet(self):
        return fit_local(self.heads, reviewed_pairs(self.trace, self.observed))

    def test_minimal_span_symmetric_and_nonoverlap(self):
        for a, b, expected in [('abc', 'adc', ('b', 'd')), ('aaa', 'aaaa', ('', 'a')),
                               ('aabc', 'abc', ('', 'a')), ('abcd', 'xbcy', None)]:
            for left, right in [(a, b), (b, a)]:
                self.assertEqual(edit_key('occupation', left, right),
                                 ('occupation', *expected) if expected else None)
        self.assertIsNone(edit_key('occupation', 'same', 'same'))

    def test_numeric_and_ambiguous_coordinates_bypass_learning(self):
        for a, b, label in [('一号', '1号', 'alias'), ('2号', '1号', 'change'), ('01号', '1号', 'uncertain')]:
            self.assertIsNone(edit_key('residence', '杏街' + a, '杏街' + b))
            out = local_read(self.packet(), self.heads, 'residence', '杏街' + a, '杏街' + b, self.x)
            self.assertEqual((out['decision'], out['sources']), (label, []))

    def test_unrelated_scores_unchanged(self):
        p = self.packet()
        for field, a, b in [('residence', 'abc', 'abd'), ('occupation', 'abc', 'abe'),
                            ('occupation', 'abc', 'dbd')]:
            args = self.heads, field, a, b, self.x
            self.assertEqual(local_read(p, *args), local_read({}, *args))
        out = local_read(p, self.heads, 'occupation', 'qdc', 'qdd', self.x)
        self.assertEqual((out['decision'], out['sources']), ('alias', ['a:review']))

    def test_revoke_and_undo_across_restart(self):
        original = self.packet()
        scope.revoke(self.trace, 'a', 'occupation')
        self.trace = ScopedAliasTrace.replay(self.trace.ledger.ledger_events)
        packet = self.packet()
        self.assertEqual(len(packet), 1)
        key = next(iter(packet))
        for t in ('keys', 'values'):
            self.assertTrue(torch.equal(original[key][t], packet[key][t]))
        self.trace.submit('undo', 'b', 'occupation', source='user_undo', action='undo', reference='b:review')
        self.assertEqual(self.packet(), {})

    def test_opposite_labels_use_context_and_no_vote(self):
        rows = [ReviewedPair('a', 'occupation', 'abc', 'abd', 'alias', self.x),
                ReviewedPair('b', 'occupation', 'efc', 'efd', 'change', self.y)]
        p = fit_local(self.heads, rows)
        self.assertIsNone(next(iter(p.values()))['vote'])
        for x, label in [(self.x, 'alias'), (self.y, 'change')]:
            out = local_read(p, self.heads, 'occupation', 'wc', 'wd', x)
            self.assertEqual(out['decision'], label)
            self.assertNotEqual(out['vote'], label)
        self.assertTrue(torch.equal(next(iter(p.values()))['values'],
                                   next(iter(fit_local(self.heads, reversed(rows)).values()))['values']))

    def test_unconfirmed_and_misaligned_not_training(self):
        for key, row in [('a:proposal', self.alias), ('a:review', self.change)]:
            with self.assertRaises(ValueError):
                reviewed_pairs(self.trace, {key: (*row[:3], self.x)})
        rows = reviewed_pairs(self.trace, self.observed)
        with self.assertRaises(ValueError):
            fit_local(self.heads, rows + rows)
        with self.assertRaises(ValueError):
            fit_local(self.heads, [ReviewedPair('bad', 'occupation', 'abc', 'abd', 'alias', self.x * 0)])

    def test_stale_read_and_changed_receipt_fail_closed(self):
        stream = EditStream(self.heads)
        self.assertEqual(len(stream.refresh(self.trace, self.observed)), 2)
        self.assertFalse(stream.refresh(self.trace, self.observed))
        with self.assertRaisesRegex(ValueError, 'Missing'):
            stream.refresh(self.trace, {})
        with self.assertRaisesRegex(ValueError, 'Changed feature'):
            stream.refresh(self.trace, self.observed | {'a:review': (*self.alias[:3], self.y)})
        with self.assertRaisesRegex(ValueError, 'rolled back'):
            stream.refresh(ScopedAliasTrace(), self.observed)
        key = edit_key(*self.change[:3])
        retained = stream.packet[key]
        scope.revoke(self.trace, 'a', 'occupation')
        with self.assertRaisesRegex(ValueError, 'Stale'):
            stream.read(self.trace, *self.alias[:3], self.x)
        self.assertEqual(stream.refresh(self.trace, self.observed), {edit_key(*self.alias[:3])})
        self.assertIs(stream.packet[key], retained)
        self.assertFalse(stream.read(self.trace, *self.alias[:3], self.x)['sources'])

    def test_adding_and_removing_one_source_in_a_shared_group(self):
        stream = EditStream(self.heads)
        stream.refresh(self.trace, self.observed)
        key = edit_key(*self.alias[:3])
        initial = stream.packet[key]
        extra = ['occupation', 'qdc', 'qdd', 'alias']
        scope.teach(self.trace, 'c', extra)
        self.observed['c:review'] = (*extra[:3], self.y)
        self.assertEqual(stream.refresh(self.trace, self.observed), {key})
        self.assertEqual(stream.packet[key]['sources'], ['a:review', 'c:review'])
        scope.revoke(self.trace, 'c', 'occupation')
        stream.refresh(self.trace, self.observed)
        for k in ('keys', 'values'):
            self.assertTrue(torch.equal(initial[k], stream.packet[key][k]))
