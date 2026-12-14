from copy import deepcopy
import unittest
from unittest.mock import patch

from scripts import audit_spora_receipt_sources as study
from scripts.verify_spora_receipt_sources import verify_prefixes
from tests.test_spora_number_oracle import Tok

torch = study.torch


class ReceiptSourcesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.histories = [study.history.fixture(case) for case in study.CASES]
        cls.plans = study.plans(cls.histories)

    def test_all_arms_keep_question_and_observation_boundary(self):
        self.assertEqual(set(self.plans), set(study.ARMS))
        for rows in self.plans.values():
            self.assertEqual(len(rows), 16)
        for raw, label, selected, hypothesis in zip(*self.plans.values(), strict=True):
            group = (raw, label, selected, hypothesis)
            self.assertEqual(len({r['receipt'] for r in group}), 1)
            self.assertEqual(len({r['text'].split('。')[-1] for r in group}), 1)
            self.assertTrue(all(r['text'].count('？') == 1 for r in group))
            self.assertEqual(raw['text'], label['text'].replace('【实物清点】', '').replace('【领用单】', ''))
            self.assertEqual(raw['sources'], label['sources'])
            self.assertEqual(raw['sources'], hypothesis['sources'])
            self.assertIn('【假设，非记录】', hypothesis['text'])
            self.assertTrue(all(r['hypothetical'] is None for r in group[:-1]))
            self.assertEqual(selected['sources'], raw['sources'][:2] if raw['task'] == 'lookup'
                             else raw['sources'][2:])

    def test_future_revisions_and_withdrawn_counts_do_not_fill_gaps(self):
        for i in range(4):
            empty, counted, revised, lookup = self.plans['select'][4*i:4*i+4]
            self.assertEqual(empty['sources'], [])
            self.assertNotIn('清点', empty['text'])
            self.assertEqual(counted['sources'], ['late', 'today'])
            self.assertEqual(revised['sources'], ['late', 'equal'] if i < 2 else ['late'])
            self.assertEqual(lookup['sources'], ['field0', 'field1'])
            self.assertEqual(lookup['receipt'], counted['receipt'])
            self.assertNotIn('清点', lookup['text'])
        self.assertIn('今天领走3块地砖', self.plans['select'][2]['text'])
        self.assertNotIn('今天领走2枚纽扣', self.plans['raw'][10]['text'])

    def test_unseen_history_cannot_affect_a_prior_prompt(self):
        events = self.histories[0]
        prefix = study.repair.RepairBook.replay(events[:2], study.receipt.distinct)
        case = study.CASES[0]
        for arm in study.ARMS:
            row = study.render(prefix, events[1]['event_hash'], *case[:3], case[4], case[5][1], arm)
            self.assertEqual(dict(row, stream=0, task=case[4]), self.plans[arm][0])
        with self.assertRaisesRegex(ValueError, 'receipt'):
            study.render(prefix, events[-1]['event_hash'], *case[:3], case[4], case[5][1], 'select')
        with self.assertRaisesRegex(ValueError, 'Wrong case'):
            study.plans(self.histories[::-1])

    def test_isolated_replay_rejects_forged_text_sources_and_receipts(self):
        self.assertEqual(verify_prefixes(self.histories, self.plans), 64)
        for key, value in [('text', 'tomorrow'), ('sources', ['late']), ('receipt', 'missing')]:
            plans = deepcopy(self.plans)
            plans['raw'][0][key] = value
            with self.assertRaisesRegex(ValueError, 'Receipt'):
                verify_prefixes(self.histories, plans)

    def test_batch_hash_covers_values_mask_and_order(self):
        tok = Tok()
        tok.pad_token_id = 9
        prompts = [[3, 4]] + [[5]]*7
        ids, mask = study.receipt.readout.batch(prompts, 9, 'cpu')
        pin = study.batch_view(tok, ids, mask, prompts)
        saved = dict(prefill=pin, sequences=[[3, 2, 4, 9]]*8)
        self.assertEqual(len(study.verify_batch(tok, prompts, saved)), 8)
        for values, valid in ((ids.flip(0), mask), (ids, mask.flip(0))):
            with self.assertRaisesRegex(ValueError, 'first model input'):
                study.batch_view(tok, values, valid, prompts)
        for bad in (prompts[::-1], prompts[:-1]):
            with self.assertRaisesRegex(ValueError, 'Changed model input'):
                study.verify_batch(tok, bad, saved)
        altered = deepcopy(saved)
        altered['sequences'][0] = [3, 9, 4, 9]
        with self.assertRaisesRegex(ValueError, 'Invalid sequence'):
            study.verify_batch(tok, prompts, altered)

    def test_prefill_hook_on_real_generation_api_and_cleanup(self):
        tr = study.audit.transformers
        config = tr.Qwen2Config(vocab_size=16, hidden_size=8, intermediate_size=16,
                                num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                                pad_token_id=9, eos_token_id=9, bos_token_id=1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(12)
            model = tr.AutoModelForCausalLM.from_config(config).eval()
        tok = Tok()
        tok.pad_token_id = 9
        prompts = [[3, 4]] + [[5]]*7
        with patch.object(study.worlds.prior, 'LAYER', 0), patch.object(study.context, 'LIMIT', 3):
            out = study.generate(model, tok, prompts)
        self.assertEqual(len(out['sequences']), 8)
        self.assertFalse(model._forward_pre_hooks)
        with patch.object(study.context, 'generate', return_value=[]):
            with self.assertRaisesRegex(ValueError, 'No prefill'):
                study.generate(model, tok, prompts)
        self.assertFalse(model._forward_pre_hooks)
        with patch.object(study.context, 'generate', side_effect=RuntimeError('cancelled')):
            with self.assertRaisesRegex(RuntimeError, 'cancelled'):
                study.generate(model, tok, prompts)
        self.assertFalse(model._forward_pre_hooks)
