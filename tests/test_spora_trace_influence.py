from types import SimpleNamespace
import unittest

import torch

from spora import research_trace_influence as study


class Tokenizer:
    eos_token_id = 0
    words = ['EOS', '2', '4', '9', 'A', 'B', '</think>', '<think>', 'yesterday', 'today', '答案']

    def encode(self, text, **kwargs):
        return [self.words.index(text)]

    def decode(self, ids, **kwargs):
        return ' '.join(self.words[i] for i in ids)


class TraceInfluenceTests(unittest.TestCase):
    def setUp(self):
        self.tok = Tokenizer()
        self.prompt = [8, 1, 9, 2, 7]
        self.case = dict(old='2', new='4', other='9')

    def parse(self, ids):
        return study.prefix_positions(self.prompt, ids, self.case, self.tok)

    def test_stop_before_answer_or_repeated_number(self):
        for tokens, reason in [([1, 6, 2], 'missing_pair'), ([1, 0, 2], 'missing_pair'),
                               ([1, 1, 2], 'repeated_value'), ([1, 4, 2], 'label_or_distractor'),
                               ([9, 2, 3, 1], 'label_or_distractor'), ([10, 1, 2], 'label_or_distractor')]:
            self.assertEqual(self.parse(tokens), (None, reason))
        parsed, _ = self.parse([9, 2, 8, 1, 3, 6, 4])
        self.assertEqual(parsed, (self.prompt+[9, 2, 8, 1], {'old':(1,8), 'new':(3,6)}, 3))

    def test_same_number_is_key_or_control_in_paired_queries(self):
        parsed, _ = self.parse([9, 2, 8, 1])
        yesterday, indices = study.arms(*parsed, 'old', [6])
        today, reversed_indices = study.arms(*parsed, 'new', [6])
        self.assertEqual(indices, reversed_indices[::-1])
        self.assertEqual(yesterday[1], today[2])
        self.assertEqual(yesterday[4], today[3])
        for row, differences in zip(yesterday[:6], [[], [8], [6], [1], [3], [1,8]]):
            self.assertEqual([i for i,(a,b) in enumerate(zip(row, yesterday[0], strict=True)) if a!=b], differences)
        self.assertTrue(all(x == parsed[0]+[6] for x in yesterday[6:]))
        with self.assertRaises(ValueError):
            study.arms(parsed[0], {'old': (1,6), 'new': (3,8)}, 3, 'old', [6])

    def test_only_one_layer_and_position_per_patch(self):
        base = torch.arange(14*7*3).reshape(14,7,3)
        for level in range(3):
            out = study.patch(base, level, (4, 6))
            changes = (out != base).any(-1).nonzero().tolist()
            wanted = [[8+2*level,4],[9+2*level,6]]
            if level == 1:
                wanted.insert(0,[7,3])
            self.assertEqual(changes, wanted)
            self.assertTrue(torch.equal(out[8+2*level,4], base[1,4]))
            self.assertTrue(torch.equal(out[9+2*level,6], base[2,6]))

    def test_no_hook_survives_exception(self):
        layers = [torch.nn.Identity() for _ in range(28)]
        model = SimpleNamespace(model=SimpleNamespace(layers=layers))
        with self.assertRaisesRegex(RuntimeError, 'abort'):
            with study.transplant(model, (1,3)):
                raise RuntimeError('abort')
        self.assertFalse(any(m._forward_hooks for m in layers))
        with self.assertRaisesRegex(ValueError, 'order'):
            with study.transplant(model, (1,3)):
                pass
        self.assertFalse(any(m._forward_hooks for m in layers))

    def test_keep_incomplete_cases_out_of_effect_not_denominator(self):
        margins = dict(clean=1., both_key=-3.)
        for arm in ('trace','prompt','layer7','layer14','layer21'):
            margins[arm+'_key'] = -1.
            margins[arm+'_control'] = .5
        rows = [dict(key=k, reverse=b, margins=margins, top_label='outside')
                for k in ('old','new') for b in (False,True)]
        good = dict(index=0, frame=1, ended=False, answered=False, rows=rows)
        bad = dict(index=1, frame=1, ended=False, answered=False, rows=[], reason='missing_pair')
        summary = study.summarize([good,bad])
        self.assertEqual((summary['total'],summary['usable'],summary['probes']), (2,1,4))
        self.assertEqual(summary['top']['outside'],4)
        self.assertEqual(summary['effects']['trace']['advantage'],1.5)
        self.assertEqual(summary['effects']['trace']['positive_blocks'],1)
        self.assertEqual(summary['effects']['trace']['key_flips'],4)
        self.assertEqual(study.summarize([bad])['usable'],0)
        rows.pop()
        with self.assertRaisesRegex(ValueError, 'matched block'):
            study.summarize([good])
