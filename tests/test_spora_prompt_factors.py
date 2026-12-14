from datetime import date
import unittest

import torch

from scripts import audit_spora_dated_transfer as dated
from scripts import extract_spora_prompt_factors as source
from spora.research_dated_admission import DatedAdmissions
from spora.research_prompt_alignment import align, factor_summary, translation
from spora.research_scoped_alias import ScopedAliasTrace


class PromptFactors(unittest.TestCase):
    def test_endpoints_and_no_name_in_value_frame(self):
        args = 'occupation', 'x', 'y'
        self.assertEqual(list(source.questions('000', 'Li', *args)),
                         [p for p, _ in source.probe.signal.prompts(*args)])
        self.assertEqual(next(source.questions('111', 'Li', *args)),
                         'Li的职业在两份登记中分别写成“x”和“y”。你认为这两份记录有什么区别？'
                         'A：只换了说法。B：情况发生变化。请选择 A 或 B。')
        for style in source.FACTORS:
            questions = list(source.questions(style, 'Li', *args))
            self.assertEqual(len(set(questions)), 4)
            self.assertTrue(all(('Li' in p) == (style[0] == '1') for p in questions))
        self.assertEqual(list(source.questions('values', 'Li', *args)), list(source.questions('values', 'Wu', *args)))

    def test_marginal_flip_counts_separate_incorrect_stability(self):
        views = {s: [s[1], '1', '0'] for s in source.FACTORS}
        result = factor_summary(['0', '1', '1'], views)
        self.assertEqual((result['always_correct'], result['stable'], result['endpoint_flips']), (1, 2, 1))
        self.assertEqual([r['flips'] for r in result['factors'].values()], [0, 4, 0])
        del views['101']
        with self.assertRaises(ValueError):
            factor_summary(['0', '1', '1'], views)

    def test_shift_uses_only_anchor_pairs_and_identity_is_exact(self):
        reference = torch.tensor([[.6, .8], [.6, -.8]])
        other = reference * torch.tensor([-1., 1.])
        offset = translation(reference, other)
        x = reference[0]
        self.assertIs(align(x, translation(reference, reference)), x)
        self.assertTrue(torch.allclose(align(other[1], offset), reference[1]))
        for bad in (other[:1], other * 2, other * float('nan')):
            with self.assertRaises(ValueError):
                translation(reference, bad)
        with self.assertRaises(ValueError):
            align(x, x)


class DatedBindings(unittest.TestCase):
    def setUp(self):
        self.trace = ScopedAliasTrace()
        self.dates = []
        for i, (effective, observed, value, signal) in enumerate([
                (1, 1, 'a', None), (4, 4, 'b', 'change'), (2, 5, 'c', 'change'),
                (2, 6, 'd', 'change'), (3, 7, 'e', 'uncertain')]):
            current = self.trace.current('p', 'occupation')
            self.trace.submit(str(i), 'p', 'occupation', source='user_statement',
                              action='correct' if current else 'observe', signal=signal, value=value,
                              reference=current.event if current else None)
            self.dates.append(dict(event=str(i), hash=self.trace.ledger.ledger_head_hash,
                                   effective=self.day(effective).isoformat(), observed=self.day(observed).isoformat()))

    @staticmethod
    def day(n):
        return date(2025, 1, n)

    def test_history_can_be_read_before_and_after_a_late_correction(self):
        projection = DatedAdmissions(ScopedAliasTrace.replay(self.trace.ledger.ledger_events), self.dates)
        for when, cutoff, answer in [(3, 4, 'a'), (3, 5, 'c'), (3, 7, 'd'), (4, 7, 'b'), (7, 7, 'b'),
                                     (8, 7, None), (5, 8, None)]:
            result = projection.read('p', 'occupation', as_of=self.day(when), known_by=self.day(cutoff), today=self.day(7))
            self.assertEqual(result.value if result else None, answer)
        self.assertIsNone(projection.read('q', 'occupation', as_of=self.day(4), known_by=self.day(7), today=self.day(7)))
        self.assertEqual(self.trace.current('p', 'occupation').value, 'd')

    def test_missing_swapped_or_wrongly_bound_dates_fail(self):
        for bad in (self.dates[:-1], self.dates[::-1], self.dates + self.dates,
                    self.dates[:-1] + [dict(self.dates[-1], hash='wrong')],
                    self.dates[:-1] + [dict(self.dates[-1], observed='2025-01-03')]):
            with self.assertRaises(ValueError):
                DatedAdmissions(self.trace, bad)


class DatedTransfer(unittest.TestCase):
    calendar = [('2025-01-01', '2025-01-02'), ('2025-02-01', '2025-02-02'), ('2025-03-01', '2025-03-02')]

    def test_second_comparison_uses_the_actual_record(self):
        episodes = [('one', 'occupation', ['x', 'y', 'z'], 'AAB'), ('two', 'residence', ['u', 'v', 'w'], 'ABB')]
        wrong = ['change', 'alias', 'change', 'alias', 'change', 'alias']
        trace, dates, selected = dated.simulate(episodes, wrong, self.calendar)
        self.assertEqual(selected[2:], [(0, 1, 2, 'change'), (1, 0, 2, 'change')])
        counts, _ = dated.grade(trace, dates, selected, episodes, self.calendar)
        self.assertEqual((counts['final_equivalent'], counts['history_correct'], counts['off_path']), (2, 0, 2))
        self.assertEqual((counts['false_write'], counts['missed']), (1, 1))
        other = [(*row[:3], 'ABB' if row[-1] == 'AAB' else 'AAB') for row in episodes]
        self.assertEqual(dated.comparisons(episodes), dated.comparisons(other))
        self.assertEqual(dated.simulate(other, wrong, self.calendar)[0].receipts, trace.receipts)

    def test_perfect_and_always_wait_controls(self):
        cases = [('one', 'occupation', ['x', 'y', 'z'], 'AAB'), ('two', 'residence', ['u', 'v', 'w'], 'ABB')]
        for outputs, expected in [(['alias', 'change', 'change', 'change', 'change', 'alias'], (2, 0, 2)),
                                  (['uncertain'] * 6, (0, 3, 4))]:
            trace, dates, selected = dated.simulate(cases, outputs, self.calendar)
            counts, _ = dated.grade(trace, dates, selected, cases, self.calendar)
            self.assertEqual((counts['history_correct'], counts['missed'], counts['pending']), expected)
