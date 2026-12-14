import json
import tempfile
from pathlib import Path
import unittest

import torch

from scripts.verify_spora_generation_trace import check_seal, seal_snapshot, verify
from spora.event_ledger import EventLedger, digest
from spora.generation_trace import GenerationTrace, split_output, witness_value
from spora.value_experience import ValueExperienceStore


class Tokenizer:
    eos_token_id = 0
    tokens = ['EOS', '<think>', '</think>', 'draft', 'final', '\n', ' ']

    def encode(self, text, **kwargs):
        return [self.tokens.index(text)]

    def decode(self, ids, **kwargs):
        return ''.join(self.tokens[i] for i in ids)


class GenerationTraceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/'audit.sqlite3'
        self.tok = Tokenizer()
        self.prompt = [2, 1, 5]

    def start(self, count=1, streamed=True):
        trace = GenerationTrace(self.path, self.tok, self.prompt, native=True,
                                count=count, streamed=streamed, context={'route': 'off'})
        if streamed:
            trace.put(torch.tensor([self.prompt]*count))
        return trace

    def test_boundary_already_durable_before_answer(self):
        trace = self.start()
        trace.put(torch.tensor([3]))
        trace.put(torch.tensor([2]))
        with EventLedger.open(self.path) as ledger:
            self.assertEqual(ledger.events()[-1]['payload']['prefix'], [3, 2])
        with self.assertRaisesRegex(ValueError, 'Unfinished'):
            verify(self.path, self.tok)
        for token in [4, 0]:
            trace.put(torch.tensor([token]))
        trace.end()
        result = trace.finish([self.prompt+[3, 2, 4, 0]])[0]
        self.assertEqual((result['reasoning'], result['answer']), ('draft', 'final'))
        receipt = trace.commit(0)
        audit = verify(self.path, self.tok, expected_head=receipt['event_hash'])
        self.assertTrue(audit['turns'][0]['pre_answer_boundary'])
        self.assertEqual(audit['faithfulness'], 'untested')
        with self.assertRaisesRegex(ValueError, 'head'):
            verify(self.path, self.tok, expected_head='wrong')
        with EventLedger.open(self.path) as ledger:
            ledger.connection.execute("UPDATE events SET payload='{}' WHERE seq=2")
            ledger.connection.commit()
        with self.assertRaisesRegex(ValueError, 'hash'):
            verify(self.path, self.tok)

    def test_reject_posthoc_replacement(self):
        trace = self.start()
        for token in [3, 2, 4, 0]:
            trace.put(torch.tensor([token]))
        trace.end()
        with self.assertRaisesRegex(ValueError, 'disagrees'):
            trace.finish([self.prompt+[4, 2, 4, 0]])

    def test_separate_candidates_and_padding(self):
        trace = self.start(2)
        rows = [[3, 2, 4, 0, 0], [6, 3, 2, 4, 0]]
        for column in zip(*rows):
            trace.put(torch.tensor(column))
        trace.end()
        trace.finish([self.prompt+r for r in rows])
        self.assertEqual(trace.commit(1)['candidates'][1]['reasoning'], ' draft')
        self.assertEqual(verify(self.path, self.tok)['events'], 4)

    def test_unclosed_empty_reopened_and_closed(self):
        for tokens, status, answer in [([3, 0], 'unclosed', ''), ([3], 'unclosed', ''),
                                       ([2, 4, 0], 'empty', 'final'), ([1, 2, 4], 'ambiguous', ''),
                                       ([3, 2, 2, 4], 'ambiguous', '')]:
            result = split_output(self.tok, tokens, True)
            self.assertEqual((result['status'], result['answer']), (status, answer))
        self.assertIsNone(split_output(self.tok, [3, 2, 4], False)['reasoning'])

    def test_beam_output_is_not_live_evidence(self):
        trace = self.start(streamed=False)
        trace.finish([self.prompt+[3, 2, 4, 0]])
        self.assertEqual(trace.commit(0)['capture'], 'returned_sequences')
        self.assertFalse(verify(self.path, self.tok)['turns'][0]['pre_answer_boundary'])

    def test_missing_boundary_fails_even_with_valid_hashes(self):
        trace = self.start()
        trace._append('finish', dict(tokens=[[3, 2, 4, 0]], outputs=[], selected=0))
        with self.assertRaisesRegex(ValueError, 'prior boundary'):
            verify(self.path, self.tok)

    def test_external_pin_rejects_replacement_and_rollback(self):
        first = dict(events=2, head_hash='first')
        latest = dict(events=4, head_hash='latest')
        seal, pin = seal_snapshot(latest)
        check_seal(latest, seal, pin)
        for snapshot, witness in [(first, seal), (latest, seal_snapshot(latest)[0]),
                                  (first, seal_snapshot(first)[0])]:
            with self.assertRaisesRegex(ValueError, 'altered'):
                check_seal(snapshot, witness, pin)

    def test_experience_and_display_checked_independently(self):
        trace = self.start()
        for token in [3, 2, 4, 0]:
            trace.put(torch.tensor([token]))
        trace.end()
        trace.finish([self.prompt+[3, 2, 4, 0]])
        receipt = trace.commit(0)
        journal = self.path.with_suffix('.jsonl')
        display = self.path.with_suffix('.json')
        store = ValueExperienceStore(journal)
        store.record_experience('question', 'final', provenance_route='off',
                                generation_event_hash=receipt['event_hash'])
        shown = dict(generation_trace=receipt, answer='final', candidate_index=0,
                     provenance_route='off', think_mode='raw')
        display.write_text(json.dumps(shown), encoding='utf-8')
        verified = verify(self.path, self.tok, journal=journal, display=display)
        self.assertEqual(verified['snapshot']['linked'], 1)
        self.assertNotIn('draft', journal.read_text(encoding='utf-8'))
        shown['generation_trace']['candidates'][0]['reasoning'] = 'substitute'
        display.write_text(json.dumps(shown), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Displayed'):
            verify(self.path, self.tok, display=display)
        event = store.load_events()[0]
        event['answer'] = 'different'
        journal.write_text(json.dumps(event), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Incomplete journal line'):
            verify(self.path, self.tok, journal=journal)
        journal.write_text(json.dumps(event)+'\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Experience'):
            verify(self.path, self.tok, journal=journal)

    def witnessed(self, *, question='question', legacy=False):
        journal = self.path.with_suffix('.jsonl')
        if legacy:
            ValueExperienceStore(journal).record_experience('old', 'response')
        store = ValueExperienceStore(journal, before_append=lambda e: witness_value(self.path, journal, e))
        trace = GenerationTrace(self.path, self.tok, self.prompt, native=True, count=2, streamed=True,
                                context=dict(question_sha256=digest(b'question'), record_experience=True,
                                             facts=[], route='off'))
        trace.put(torch.tensor([self.prompt]*2))
        rows = [[3, 2, 4, 0], [4, 2, 3, 0]]
        for column in zip(*rows):
            trace.put(torch.tensor(column))
        trace.end()
        trace.finish([self.prompt + row for row in rows])
        receipt = trace.commit(0)
        key = store.record_experience(question, 'final', provenance_route='off', provenance_facts=[],
                                      generation_event_hash=receipt['event_hash'])
        return store, key

    def test_linked_feedback_and_legacy_prefix(self):
        store, key = self.witnessed(legacy=True)
        store.record_feedback(key, '很好')
        store.record_outcome(key, 'mixed', source='runtime')
        store.record_candidate_choice(key, ['final', 'draft'], 1)
        snapshot = verify(self.path, self.tok, journal=store.path)['snapshot']
        self.assertEqual((snapshot['witnessed_events'], snapshot['unwitnessed_prefix']), (4, 1))
        with self.assertRaisesRegex(ValueError, 'matching journal'):
            verify(self.path, self.tok)
        raw = store.path.read_bytes()
        for changed in [raw.replace(b'old', b'older'), raw.replace(b'positive', b'negative'),
                        raw.replace(b'mixed', b'failure'), raw.replace(b'question', b'another'),
                        raw.splitlines(keepends=True)[0]+raw, b''.join(raw.splitlines(keepends=True)[:-1])]:
            store.path.write_bytes(changed)
            with self.assertRaisesRegex(ValueError, 'witnesses'):
                verify(self.path, self.tok, journal=store.path)

    def test_wrong_question_even_with_matching_event_digest(self):
        store, _ = self.witnessed(question='different')
        with self.assertRaisesRegex(ValueError, 'input'):
            verify(self.path, self.tok, journal=store.path)

    def test_wrong_candidate_even_with_matching_event_digest(self):
        store, key = self.witnessed()
        store.record_candidate_choice(key, ['final', 'substituted'], 1)
        with self.assertRaisesRegex(ValueError, 'Candidate'):
            verify(self.path, self.tok, journal=store.path)

    def test_outcome_requires_prior_target(self):
        store, _ = self.witnessed()
        store.record_outcome('other', 'success', source='runtime')
        with self.assertRaisesRegex(ValueError, 'referenced experience'):
            verify(self.path, self.tok, journal=store.path)

    def test_interrupted_pair_and_unavailable_trace(self):
        store, key = self.witnessed()
        witness_value(self.path, store.path, dict(kind='value_feedback', experience_id=key))
        with self.assertRaisesRegex(ValueError, 'witnesses'):
            verify(self.path, self.tok, journal=store.path)
        before = store.path.read_bytes()
        self.path = self.path.with_name('missing.sqlite3')
        with self.assertRaisesRegex(ValueError, 'unavailable'):
            store.record_feedback(key, '很好')
        self.assertEqual(before, store.path.read_bytes())
