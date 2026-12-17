"""Exercise the pinned reader without allocating the language model."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from scripts import history_site_ablation as sites
from scripts import probe_spora_history_intervention as probe
from spora.integrated_checkpoint import load_integrated
from tests.test_integrated_open_base import Base, Decoder

torch = probe.torch


class FixedInput(Base):
    """One fixed decoder step, with no language weights or answer channel."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=1536)
        self.model.layers = torch.nn.ModuleList(Decoder() for _ in range(18))

    def forward(self, input_ids):
        x = torch.zeros(1, 1, self.config.hidden_size, dtype=torch.float16)
        return SimpleNamespace(logits=super().forward(x))

    def generate(self, input_ids, **kwargs):
        if set(kwargs) != {'use_cache', 'do_sample', 'temperature', 'top_p', 'max_new_tokens',
                           'pad_token_id', 'eos_token_id'}:
            raise AssertionError('Unexpected generation options')
        self(input_ids)
        return torch.cat((input_ids, torch.zeros_like(input_ids)), dim=1)


class HistoryInterventionTests(unittest.TestCase):
    def test_crossed_pairs(self):
        cases = list(probe.crossed_cases())
        self.assertEqual(len(cases), 16)
        self.assertEqual(len({(c['varied'], c['question'], c['arm']) for c in cases}), 16)
        for a, b in zip(cases[::2], cases[1::2], strict=True):
            self.assertEqual((a['arm'], b['arm']), ('baseline', 'swap'))
            self.assertEqual(a['question'], b['question'])
            self.assertEqual(a['varied'], b['varied'])
            j = 0 if a['varied'] == 'past' else 2
            self.assertEqual([i for i in range(3) if a['events'][i] != b['events'][i]], [j])
            self.assertEqual({a['events'][j][1], b['events'][j][1]}, {4, 7})
            for case in (a, b):
                self.assertFalse(set(probe.KEYS[:2]) & {k for k, _ in case['events']})
                self.assertEqual(case['events'][2-j][1], 0)
                self.assertEqual(case['expected'], case['events'][0 if case['mode'] == 'past' else 2][1])

    def test_one_change_at_a_time(self):
        cases = list(probe.cases())
        self.assertEqual(len(cases), 16)
        for i in range(0, len(cases), 4):
            group = cases[i:i + 4]
            self.assertEqual(len({c['question'] for c in group}), 1)
            self.assertEqual(tuple(c['arm'] for c in group), probe.ARMS)
            for case, changes in zip(group, ([], [0], [1], [])):
                self.assertEqual([j for j, (x, y) in enumerate(zip(group[0]['events'], case['events']))
                                  if x != y], changes)
                self.assertEqual(case['expected'], case['events'][0 if case['mode'] == 'past' else 2][1])

    def test_score_only_complete_final_answers(self):
        tok = Mock(eos_token_id=0)
        question = '小雨以前喜欢喝什么？'
        for text, status in [('豆浆</think>酸奶。', '酸奶'), ('豆浆', 'ambiguous'),
                             ('</think>小雨现在喜欢喝豆浆。', 'ambiguous'),
                             ('</think>豆浆或酸奶', 'ambiguous'), ('</think>小雨以前喜欢喝豆浆。', '豆浆')]:
            tok.decode.return_value = text
            self.assertEqual(probe.classify(tok, [1, 0], question), status)
            self.assertEqual(probe.classify(tok, [1], question), 'truncated')

    def test_host_guard(self):
        gib = 1024**3
        probe.check_resources(3*gib, 5*gib, 3*gib)
        for args in [(1, 5, 3), (3, 3, 3), (3, 5, 1)]:
            with self.assertRaises(RuntimeError):
                probe.check_resources(*(n*gib for n in args))

    @unittest.skipUnless(probe.CHECKPOINT.is_file() and (probe.loader.MODEL / 'model.safetensors').is_file(),
                         'Requires local integrated checkpoint and base digest')
    def test_pinned_reader_with_fixed_hidden_input(self):
        self.assertEqual(probe.loader.sha(probe.CHECKPOINT), probe.PINS[0])
        base = FixedInput()
        decoder, model, _ = load_integrated(probe.CHECKPOINT, base, probe.loader.MODEL)
        self.assertEqual(decoder.layer_indices, (5, 17))
        tok = Mock(eos_token_id=0)
        tok.apply_chat_template.return_value = '<think>'
        from transformers import BatchEncoding
        tok.return_value = BatchEncoding(dict(input_ids=torch.tensor([[3]])))
        chat = SimpleNamespace(base=base, decoder=decoder.eval(), organism=model.eval(), tokenizer=tok)
        rows, samples = [], {}
        with torch.inference_mode():
            for case in probe.crossed_cases():
                key = case['events'][0][0]
                soft = tuple(torch.nn.functional.normalize(site.current_basis[key:key+1].float(), dim=-1)
                             for site in model.memories)
                args, expected, pred = probe.read_case(model, case, soft)
                self.assertEqual(pred, case['expected'])
                trace, _ = probe.capture(chat, case['question'], args, expected)
                self.assertEqual(len(trace['sites']), 2)
                self.check_reader_masks(chat, case, args, expected, pred, trace)
            for case in probe.cases():
                key = case['events'][0][0]
                soft = tuple(torch.nn.functional.normalize(site.current_basis[key:key+1].float(), dim=-1)
                             for site in model.memories)
                args, expected, pred = probe.read_case(model, case, soft)
                self.assertEqual(pred, None if case['arm'] == 'off' else case['expected'])
                trace, sample = probe.capture(chat, case['question'], args, expected)
                rows.append(dict(**case, **trace))
                samples[case['question'], case['arm']] = sample
                sites = trace['sites']
                self.assertEqual(len(sites), 0 if case['arm'] == 'off' else 2)
                if case['arm'] == 'baseline':
                    with self.assertRaisesRegex(ValueError, 'Unexpected decoder argument'):
                        probe.capture(chat, case['question'], dict(args, memory_output_tokens=[1]), expected)
        probe.compare(rows[::-1], samples)
        self.check_current_rewrite(model, rows, samples)
        for row in rows:
            for site in row['sites']:
                self.assertGreater(site['norm'], 0)
                if row['arm'] == 'baseline':
                    self.assertEqual((site['read_l2'], site['residual_l2']), (0, 0))
                if row['mode'] == 'past' and row['arm'] == 'history':
                    self.assertGreater(site['read_l2'], 0)
                    self.assertGreater(site['residual_l2'], 0)
        rows[1]['prompt'] = 'different'
        with self.assertRaisesRegex(ValueError, 'matched prompt'):
            probe.compare(rows, samples)

    def check_reader_masks(self, chat, case, args, expected, prediction, original):
        # FixedInput supplies a constant token. Compare hidden outputs, not language choices.
        question = case['question']
        off, _ = probe.capture(chat, question, {}, [], limit=1)
        off['prediction'] = None
        ref = dict(original, expected=case['expected'], prediction=prediction)
        outputs = {}
        for mask in ('off', 'five', 'seventeen', 'both'):
            with self.subTest(question=question, arm=case['arm'], varied=case['varied'], mask=mask):
                with sites.intervene(chat.decoder, mask):
                    trace, _ = probe.capture(chat, question, args, expected, limit=1)
                sites.check_trace(mask, dict(trace, prediction=prediction), ref, off)
                outputs[mask] = trace['logits']
        self.assertEqual(len(set(outputs.values())), 4)
        restored, _ = probe.capture(chat, question, args, expected, limit=1)
        self.assertEqual(restored, original)

    def check_current_rewrite(self, model, rows, samples):
        # With orthogonal entity keys and two trusted writes, the old target
        # contributes eta * (1 - eta) to the final read at the same unit key.
        self.assertEqual(model.config.current_address, 'orthogonal')
        for row in rows:
            if row['mode'] != 'current' or row['arm'] != 'baseline':
                continue
            q = row['question']
            changed = next(r for r in rows if r['question'] == q and r['arm'] == 'history')
            old = torch.tensor([r['events'][0][1] for r in (row, changed)])
            embeddings = model.embedding(old + model.config.value_start)
            for i, site in enumerate(model.memories):
                eta = site.log_lr.sigmoid()
                a, b = site.target(embeddings)
                predicted = eta * (1 - eta) * (b - a)
                before = samples[q, 'baseline'][1][i][0]
                after = samples[q, 'history'][1][i][0]
                torch.testing.assert_close((after - before).flatten(), predicted, atol=5e-6, rtol=1e-5)
                peer = samples[q, 'other'][1][i][0]
                torch.testing.assert_close(peer, before, atol=5e-6, rtol=0)
