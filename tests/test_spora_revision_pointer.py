import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts.audit_spora_revision_pointer import answer, memory_tensors


class RevisionPointerTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = SimpleNamespace(encode=lambda text, **kw: list(map(ord, text)),
                                         decode=lambda ids: ''.join(map(chr, ids)), all_special_ids=[0])
        address = {'identity_text': 'Sam', 'key': 2, 'relation_label': 'residence'}
        self.evidence = {**address, 'kind': 'structured_revision_pair', 'records': [
            {**address, 'fact_text': 'new', 'revision': 8}, {**address, 'fact_text': 'old', 'revision': 3}]}

    def test_decoded_memory_order_is_not_chronologically_resorted(self):
        tensors = memory_tensors(self.tokenizer, self.evidence, 'cpu')
        self.assertEqual([self.tokenizer.decode(t.tolist()) for t in tensors], ['new', 'old'])

    def test_rejects_cross_address_or_missing_record(self):
        for field, other in [('key', 1), ('identity_text', 'other'), ('relation_label', 'occupation'),
                             ('revision', 8), ('fact_text', ''), ('fact_text', '\x00')]:
            records = self.evidence['records']
            pair = {**self.evidence, 'records': [records[0], {**records[1], field: other}]}
            with self.assertRaises(ValueError):
                memory_tensors(self.tokenizer, pair, 'cpu')
        self.evidence['records'].pop()
        with self.assertRaises(ValueError):
            memory_tensors(self.tokenizer, self.evidence, 'cpu')

    def test_miss_and_single_never_select_pointer(self):
        for evidence in [None, {'kind': 'structured_memory_miss'}, {'kind': 'structured_memory_answer'}]:
            with patch('scripts.audit_spora_revision_pointer.revision_evidence', return_value=evidence):
                self.assertEqual(answer(Mock(), Mock(), 'question', 'pointer')['route'], 'unchanged')

    def test_reader_does_not_require_coverage_or_replace_eos(self):
        chat = Mock(tokenizer=self.tokenizer, base=SimpleNamespace(device='cpu'))
        self.tokenizer.eos_token_id = 0
        with patch('scripts.audit_spora_revision_pointer.revision_evidence', return_value=self.evidence), \
                patch('scripts.audit_spora_dual_version_reply.reply', return_value={'token_ids': [0], 'answer': ''}) as decoder:
            row = answer(chat, Mock(), 'only the question', 'pointer')
        self.assertEqual(row['result']['answer'], '')
        self.assertTrue(row['result']['ended'])
        self.assertEqual(decoder.call_args.args[3], 'only the question')
        self.assertFalse(decoder.call_args.kwargs['require_coverage'])
        self.assertFalse(decoder.call_args.kwargs['complete_on_eos'])
