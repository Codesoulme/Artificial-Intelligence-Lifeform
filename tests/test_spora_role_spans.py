import unittest
from datetime import date

import torch

from scripts import audit_spora_span_terms as audit
from scripts import probe_spora_role_spans as probe
from spora import research_role_spans as study
from spora.research_context_evidence import Note
from spora.research_span_terms import locate, resolve


class SpanTests(unittest.TestCase):
    def test_source_offsets_preserve_original_slices(self):
        text = '  李明拿了红卡， 赵安拿了蓝卡； 绿卡无人领。'
        parts = list(study.spans(text))
        self.assertEqual([s for _, _, s in parts], ['李明拿了红卡', '赵安拿了蓝卡', '绿卡无人领'])
        for start, stop, s in parts:
            self.assertEqual(text[start:stop], s)

    def test_mentions_follow_roster_not_position(self):
        names = ('李明', '赵安')
        self.assertEqual(study.mask('赵安与李明', names), '乙与甲')
        for i, s in enumerate(('李明', '赵安', '其他', '赵安与李明')):
            self.assertEqual(study.explicit(s, names), i)
        with self.assertRaises(ValueError):
            study.mask('小明', ('明', '小明'))

    def test_no_evidence_or_tie_is_not_a_person(self):
        self.assertIsNone(study.unique([1., 1., 0.]))
        self.assertEqual(study.unique([-.3, -.2, -.4]), 1)
        with self.assertRaises(ValueError):
            study.unique([1., float('nan')])
        with self.assertRaises(ValueError):
            study.inspect('甲拿红卡', '', ('甲', '乙'), {}, None)

    def test_exact_interaction_and_ambiguous_lookup(self):
        names = ('甲', '乙')
        text = '甲拿红卡，乙拿蓝卡，白卡没人领'
        terms = ['红卡', '蓝卡', '白卡', '绿卡']
        for _, _, s in study.spans(text):
            terms.extend((s, *study.windows(s)))
        bank = dict(zip(dict.fromkeys(terms), torch.eye(len(set(terms))), strict=True))
        head = study.fit([(s, i) for i, s in enumerate(terms[:4])], bank)
        detail = study.inspect(text, '蓝卡', names, bank, head)
        self.assertEqual(detail['picks'], dict(literal=1, pooled=None, local=1))
        self.assertEqual(detail['spans'][1]['matches'], [2])
        self.assertTrue(all(i is None for i in study.inspect(text, '绿卡', names, bank, head)['picks'].values()))
        repeated = study.inspect('甲拿红卡，甲拿红卡', '红卡', names, bank, head)
        self.assertIsNone(repeated['picks']['literal'])
        self.assertIsNone(repeated['picks']['local'])

    def test_latest_snapshot_and_delayed_correction(self):
        days = [date(2026, 2, i) for i in range(1, 7)]
        scope = ('a', 'b', 'c', 'd')
        notes = [Note(scope, days[0], days[0], 'first'),
                 Note(scope, days[1], days[2], 'second'),
                 Note(scope, days[1], days[3], 'corrected', days[4]),
                 Note(('a', 'b', 'c', 'e'), days[1], days[4], 'other')]
        for i, expected in enumerate([(0, 'first'), (0, 'first'), (1, 'second'), (2, 'corrected'), None, None]):
            self.assertEqual(study.current(notes, scope, as_of=days[1], known_by=days[i]), expected)
        self.assertEqual(study.current(notes, scope, as_of=days[0], known_by=days[5]), (0, 'first'))

    def test_balanced_exchange_and_paraphrase_separation(self):
        _, rows, _ = probe.inputs()
        for i in range(144, len(rows), 6):
            block = rows[i:i+6]
            self.assertEqual(len({tuple(sorted(r.record)) for r in block}), 1)
            self.assertEqual(len({r.query for r in block}), 1)
            self.assertEqual(sorted(r.span for r in block), [0, 0, 1, 1, 2, 2])
            self.assertEqual(sorted(min(r.label, 2) for r in block), [0, 0, 1, 1, 2, 2])
            for r in block:
                piece = list(study.spans(r.record))[r.span][2]
                if r.group.endswith('alias'):
                    self.assertNotIn(r.query, r.record)
                else:
                    self.assertIn(r.query, piece)

    def test_correct_guess_is_not_grounded_without_the_right_span(self):
        pred = dict.fromkeys(('whole', 'literal_names', 'literal', 'pooled', 'local', 'oracle'), 0)
        row = dict(gold=0, gold_span=2, pred=pred, picks=dict(literal=2, pooled=2, local=0))
        report = probe.summarize([row]*6)
        self.assertEqual(report['local']['correct'], 6)
        self.assertEqual(report['local']['grounded'], 0)
        self.assertEqual(report['literal']['grounded'], 6)


class TermTests(unittest.TestCase):
    def setUp(self):
        events = audit.catalog(probe.read(probe.DATA))
        self.pending, self.active, self.revoked = audit.snapshots(events)

    def test_only_the_reviewed_term_follows_reassignment(self):
        for trace in (self.pending, self.revoked):
            self.assertIsNone(resolve(trace, 'produce', '马铃薯'))
            self.assertIsNone(locate(trace, 'produce', '甲种土豆', '马铃薯'))
            self.assertIsNotNone(locate(trace, 'produce', '甲种土豆', '土豆'))
        resolution = resolve(self.active, 'produce', '马铃薯')
        self.assertEqual((resolution.value, resolution.review is not None), ('土豆', True))
        earlier = locate(self.active, 'produce', '甲种土豆，乙种番茄', '马铃薯')
        later = locate(self.active, 'produce', '甲种番茄，乙种土豆', '马铃薯')
        self.assertEqual((earlier.index, later.index), (0, 1))
        self.assertEqual(earlier.review, later.review)
        self.assertIsNone(locate(self.active, 'duty', '甲种土豆', '马铃薯'))
        self.assertIsNone(locate(self.active, 'produce', '乙种番茄', '马铃薯'))
        self.assertIsNone(locate(self.active, 'produce', '甲种土豆，乙种土豆', '马铃薯'))

    def test_term_revision_expires_confirmation_even_when_word_restored(self):
        trace = self.active
        self.assertEqual(trace.submit('change', 'produce:0', 'produce', source='user_statement',
                                      action='correct', signal='change', value='黄瓜', reference='produce:0'),
                         'corrected')
        self.assertIsNone(locate(trace, 'produce', '甲种黄瓜', '马铃薯'))
        self.assertEqual(trace.submit('undo', 'produce:0', 'produce', source='user_undo', action='undo',
                                      reference='change'), 'restored')
        self.assertIsNone(locate(trace, 'produce', '甲种土豆', '马铃薯'))
        self.assertEqual(locate(trace, 'produce', '甲种土豆', '土豆').version, 'undo')

    def test_ambiguous_catalog_does_not_pick_by_order(self):
        trace = self.active
        trace.submit('other', 'different', 'produce', source='user_statement', action='observe', value='马铃薯')
        self.assertIsNone(locate(trace, 'produce', '甲种土豆', '马铃薯'))
