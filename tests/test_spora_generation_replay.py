import copy
import io
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

from scripts.replay_spora_generation import check_generation, first_difference, reconstruct, replay
from scripts.verify_spora_generation_trace import verified_snapshot
from spora.generation_trace import GenerationTrace


class Tokenizer:
    pad_token_id = eos_token_id = 0
    tokens = ['EOS', '<think>', '</think>', 'original', 'substitute', 'final', 'question']

    def encode(self, text, **kwargs):
        return [self.tokens.index(t) for t in text.split()]

    def decode(self, tokens, **kwargs):
        return ' '.join(self.tokens[t] for t in tokens)

    def apply_chat_template(self, messages, **kwargs):
        return ' '.join([m['content'] for m in messages]+['<think>'])


class Decoder:
    config = SimpleNamespace(vocab_size=7)
    device = 'cpu'
    tokens = [3, 2, 5, 0]
    prefill = tokens

    def __call__(self, input_ids, use_cache, logits_to_keep):
        self.prefill_input = input_ids[0].tolist()
        logits = torch.nn.functional.one_hot(torch.tensor([self.prefill]), 7).float()
        return SimpleNamespace(logits=logits[:, -logits_to_keep:])

    def generate(self, input_ids, **kwargs):
        self.regen_input = input_ids[0].tolist()
        return torch.tensor([self.regen_input+self.tokens])


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.request = dict(question='question', mode='off', reset=True, budget=4)
        self.tok = Tokenizer()
        self.model = Decoder()
        self.start = reconstruct(self.request, [], self.tok, None)
        self.finish = dict(tokens=[self.model.tokens], outputs=[dict(answer='final', ended=True, status='observed')])

    def test_causal_offset_and_no_leak_in_regeneration(self):
        row = check_generation(self.model, self.start, self.finish, full=False)
        self.assertEqual(self.model.prefill_input, [6, 1, 3, 2, 5])
        self.assertEqual(row['method'], 'parallel')
        self.assertIsNone(row['mismatch'])
        self.model.prefill = [4, 2, 5, 0]
        row = check_generation(self.model, self.start, self.finish, full=False)
        self.assertEqual(self.model.regen_input, [6, 1])
        self.assertEqual(row['parallel_differences'], [0])
        self.assertIsNone(row['mismatch'])

    def test_consistent_but_wrong_transcript_detected_before_sealing(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'synthetic.sqlite3'
            trace = GenerationTrace(path, self.tok, [6, 1], native=True, count=1, streamed=True,
                                    context=self.start['context'])
            trace.put(torch.tensor([[6, 1]]))
            substituted = [4, 2, 5, 0]
            for token in substituted:
                trace.put(torch.tensor([token]))
            trace.end()
            trace.finish([[6, 1]+substituted])
            trace.commit(0)
            report, finishes = verified_snapshot(path, self.tok)
            self.assertEqual(report['events'], 3)
            with self.assertRaisesRegex(ValueError, 'Input or decode policy mismatch at turn 0'), redirect_stdout(io.StringIO()):
                replay([self.request], finishes, self.tok, None, self.model)

    def test_first_difference_includes_length(self):
        self.assertEqual(first_difference([3, 2], [3, 2, 0]), 2)
        self.assertEqual(first_difference([3, 5, 2], [3, 2, 0]), 1)
        self.assertIsNone(first_difference([2], [2]))

    def test_reject_premature_stop_and_interleaved_eos(self):
        for tokens in [[], [3], [3, 0, 5, 0], [3, 2, 5, 5, 0]]:
            with self.assertRaisesRegex(ValueError, 'stop'):
                check_generation(self.model, self.start, dict(tokens=[tokens]), full=False)

    def test_reject_different_context_even_if_final_answer_matches(self):
        for field, value in [('adapter', True), ('forced_prefix', [3]), ('facts', ['claim']),
                             ('reflection_sources', ['claim']), ('structural_memory', True)]:
            modified = copy.deepcopy(self.start)
            modified['context'][field] = value
            with self.assertRaisesRegex(ValueError, 'policy'):
                replay([self.request], {1: ('turn', modified, self.finish)}, self.tok, None, self.model)
        for request in [dict(self.request, question='substitute'), dict(self.request, budget=5)]:
            with self.assertRaisesRegex(ValueError, 'policy'):
                replay([request], {1: ('turn', self.start, self.finish)}, self.tok, None, self.model)

    def test_memory_comparison_never_claims_autonomous_generation(self):
        self.start['context']['forced_prefix'] = [3, 2, 5, 0]
        result = check_generation(None, self.start, self.finish, full=True)
        self.assertEqual(result, dict(method='memory', mismatch=None))
        self.start['context']['forced_prefix'][1] = 5
        self.assertEqual(check_generation(None, self.start, self.finish, full=True)['mismatch'], 1)
