from copy import deepcopy
import json
import unittest
from unittest.mock import Mock

from scripts import score_spora_history_intervention as score

probe = score.probe


class PairTests(unittest.TestCase):
    def setUp(self):
        self.tok = Mock(eos_token_id=0)
        self.tok.apply_chat_template.return_value = probe.torch.tensor([[12]])
        self.tok.decode.side_effect = lambda ids, **kw: '</think>' + probe.VALUE_WORDS[ids[0]-1]
        rows = []
        for case in json.loads(json.dumps(list(probe.cases()))):
            off = case['arm'] == 'off'
            switch = case['mode'] == 'past' and case['arm'] == 'history'
            site = dict(address='a', read='r', residual='d', norm=1., read_l2=0., residual_l2=0.)
            rows.append(dict(**case, tokens=[case['expected']+1, 0], steps=2,
                             prompt=probe.digest(self.tok.apply_chat_template.return_value),
                             prediction=None if off else case['expected'], sites=[] if off else [site, site],
                             logits='changed' if switch else 'ref', first_tv=.01 if switch else 0.,
                             same_tokens=not switch, status=probe.VALUE_WORDS[case['expected']]))
        self.run_a = dict(base=probe.loader.WEIGHT_SHA, pins=list(probe.PINS), layers=[5, 17],
                          input_rows=True, streamed_mlps=list(probe.STREAM_LAYERS), cap=probe.CAP,
                          limit=96, peak=1, reserved=2, reverse=False, rows=rows)

    def check(self):
        return score.verify_pair(self.run_a, dict(deepcopy(self.run_a), reverse=True, peak=2), self.tok)

    def test_single_run_protocol(self):
        self.assertEqual(len(score.verify_run(self.run_a, self.tok, reverse=False)), 16)
        for change in (dict(reverse=0), dict(reverse=True), dict(rows=self.run_a['rows'][:-1]),
                       dict(reserved=probe.CAP + 1), dict(layers=[17, 5])):
            with self.subTest(fields=list(change)), self.assertRaises(ValueError):
                score.verify_run(dict(self.run_a, **change), self.tok, reverse=False)

    def test_forward_cannot_replace_reverse(self):
        with self.assertRaisesRegex(ValueError, 'Protocol'):
            score.verify_pair(self.run_a, self.run_a, self.tok)

    def test_scoring(self):
        results = score.summarize(self.check())
        self.assertEqual(results['past:history']['both_correct'], 2)
        self.assertEqual(results['past:history']['first_difference'], [1, 1])
        self.assertEqual(results['current:history']['first_difference'], [None, None])
        self.assertEqual(results['current:history']['both_correct'], 2)
        self.assertNotIn('both_correct', results['past:off'])
        for row in self.run_a['rows'][4:8]:
            row.update(tokens=[1, 0], status=probe.VALUE_WORDS[0])
        results = score.summarize(self.check())
        self.assertEqual(results['current:history']['both_correct'], 1)
        self.assertEqual(results['current:other']['both_correct'], 1)
        self.assertEqual(results['current:other']['same_tokens'], 2)

    def test_first_difference(self):
        self.assertIsNone(score.first_difference([3] * 96, [3] * 96))
        self.assertEqual(score.first_difference([3, 2, 0], [3, 2, 1, 0]), 3)
        self.assertEqual(score.first_difference([3], [3, 2]), 2)

    def test_crossed_verification(self):
        self.tok.encode.return_value = [9]
        self.tok.decode.side_effect = lambda ids, **kw: (
            '</think>' + probe.VALUE_WORDS[ids[1]-1] if ids[0] == 9 else '酸奶')
        rows = self.run_a['rows']
        template = rows[0]
        self.run_a['protocol'] = 'crossed-v1'
        for i, case in enumerate(json.loads(json.dumps(list(probe.crossed_cases())))):
            value = case['expected']
            rows[i] = dict(template, **case, prediction=value, tokens=[9, value+1, 0],
                           steps=3, status=probe.VALUE_WORDS[value],
                           same_tokens=case['arm'] == 'baseline' or case['mode'] != case['varied'],
                           logits=str(value))
        with self.assertRaisesRegex(ValueError, 'Protocol'):
            self.check()
        reverse = dict(deepcopy(self.run_a), reverse=True)
        verified = score.verify_pair(self.run_a, reverse, self.tok, crossed=True)
        summary = score.summarize_crossed(verified, self.tok)
        self.assertEqual(summary['groups']['all']['correct'], 16)
        self.assertEqual(sum(v['both_correct'] for v in summary['pairs'].values()), 8)
        with self.assertRaisesRegex(ValueError, 'order'):
            score.verify_run(dict(self.run_a, rows=rows[::-1]), self.tok, reverse=False, crossed=True)
        for row in rows[2:4]:
            row.update(tokens=[9, 8, 0], status='酸奶', logits='7')
        rows[0].update(tokens=[8]*96, steps=96, status='truncated')
        verified = score.verify_run(self.run_a, self.tok, reverse=False, crossed=True)
        summary = score.summarize_crossed(verified, self.tok)
        self.assertEqual(summary['pairs']['current:hold']['both_correct'], 1)
        self.assertEqual(summary['pairs']['past:switch']['both_correct'], 1)
        self.assertEqual(summary['groups']['all']['truncated:no_boundary'], 1)
        self.assertEqual(summary['groups']['all']['correct'], 13)

    def test_holdout_plan(self):
        cases = list(probe.crossed_cases(holdout=True))
        self.assertEqual(len(cases), 16)
        for i, (case, dev) in enumerate(zip(cases, probe.crossed_cases(), strict=True)):
            name, key = ('小林', 6) if i < 8 else ('阿宁', 22)
            events = list(dev['events'])
            for j in (0, 2):
                events[j] = (key, events[j][1])
            self.assertEqual(case, dict(dev, question=name + dev['question'][2:], events=events))

    def test_holdout_pair(self):
        self.tok.encode.return_value = [9]
        self.tok.decode.side_effect = lambda ids, **kw: '</think>' + probe.VALUE_WORDS[ids[1]-1]
        rows = []
        for case in json.loads(json.dumps(list(probe.crossed_cases(holdout=True)))):
            value = case['expected']
            first = 9 if value == 7 else 8
            stats = dict(probability=.7 if first == 9 else .1, rank=1 if first == 9 else 3,
                         greedy=first, tied_top=1)
            rows.append(dict(self.run_a['rows'][0], **case, tokens=[first, value+1, 0], steps=3,
                             prediction=value, status=probe.VALUE_WORDS[value], boundary=stats,
                             logits=str(value), first_tv=.65 if case['arm'] == 'swap' and value else 0.,
                             same_tokens=case['arm'] == 'baseline' or value == 0))
        run = dict(self.run_a, rows=rows, protocol='crossed-holdout-v1')
        reverse = dict(deepcopy(run), reverse=True)
        verified = score.verify_pair(run, reverse, self.tok, holdout=True)
        pairs = score.summarize_crossed(verified, self.tok, holdout=True)['contrasts']
        self.assertEqual(len(pairs), 4)
        for pair in pairs:
            self.assertTrue(pair['higher'] and pair['better_rank'] and pair['both_correct'])
            self.assertTrue(pair['targets']['酸奶']['first'])
            self.assertFalse(pair['targets']['豆浆']['first'])
        for args in ({}, dict(crossed=True), dict(crossed=True, holdout=True)):
            with self.assertRaisesRegex(ValueError, 'Protocol'):
                score.verify_run(run, self.tok, reverse=False, **args)
        with self.assertRaisesRegex(ValueError, 'order'):
            score.verify_run(dict(run, rows=rows[::-1]), self.tok, reverse=False, holdout=True)
        saved = rows[0]['boundary']
        for change in (dict(probability=float('nan')), dict(probability=-.1), dict(probability=.01),
                       dict(rank=True), dict(rank=0), dict(rank=1), dict(greedy=9), dict(tied_top=3)):
            rows[0]['boundary'] = dict(saved, **change)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'boundary'):
                score.verify_run(run, self.tok, reverse=False, holdout=True)

    def test_order_disagreement(self):
        other = dict(deepcopy(self.run_a), reverse=True)
        other['rows'][1]['logits'] = 'different'
        with self.assertRaisesRegex(ValueError, 'order'):
            score.verify_pair(self.run_a, other, self.tok)

    def test_truncation_stages(self):
        tok = Mock()
        for text, label in [('茶', 'no_boundary'), ('</think> ', 'no_body'),
                            ('</think>茶', 'body_started'), ('</think>茶</think>', 'multiple_boundaries')]:
            tok.decode.return_value = text
            self.assertEqual(score.truncation_stage(tok, [1]), label)

    def test_matching_but_invalid(self):
        original = self.run_a['rows'][0]
        for change in (dict(tokens=[1, 2]), dict(tokens=[0, 0]), dict(steps=97),
                       dict(status='truncated'), dict(arm='off'), dict(prompt='wrong'),
                       dict(sites=[]), dict(first_tv=float('nan')), dict(same_tokens=False)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.run_a['rows'][0] = dict(original, **change)
                self.check()
