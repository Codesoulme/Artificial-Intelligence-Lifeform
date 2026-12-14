import json
from pathlib import Path
import tempfile
import unittest

from scripts.checkpoint_spora_trace import checkpoint, observe
from scripts.verify_spora_time_probe import study, verify_rows
from spora.event_ledger import EventLedger
from spora.generation_trace import GenerationTrace, witness_value
from spora.value_experience import ValueExperienceStore
from tests.test_spora_generation_trace import Tokenizer


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/'trace.sqlite3'
        self.tok = Tokenizer()
        self.write_turn(self.path)

    def write_turn(self, path):
        trace = GenerationTrace(path, self.tok, [1], native=True, count=1,
                                streamed=False, context={'route': 'off'})
        trace.finish([[1, 3, 2, 4, 0]])
        return trace.commit(0)['event_hash']

    def issue(self, **kwargs):
        statement, _ = observe(self.path, self.tok, **kwargs)
        doc, pin = checkpoint(statement)
        return dict(previous=json.loads(json.dumps(doc)), pin=pin)

    def test_new_events_are_not_certified_by_old_pin(self):
        first = self.issue()
        self.assertEqual(observe(self.path, self.tok, **first)[1], 0)
        self.write_turn(self.path)
        statement, added = observe(self.path, self.tok, **first)
        self.assertEqual((added, statement['previous_fingerprint']), (2, first['pin']))
        second = self.issue(**first)
        self.assertEqual(observe(self.path, self.tok, **second)[1], 0)
        with self.assertRaisesRegex(ValueError, 'altered'):
            observe(self.path, self.tok, previous=first['previous'], pin=second['pin'])
        first['previous']['statement']['snapshot']['events'] += 2
        with self.assertRaisesRegex(ValueError, 'altered'):
            observe(self.path, self.tok, **first)

    def test_valid_alternate_and_shorter_ledger_fail(self):
        first = self.issue()
        alternate = self.path.with_name('alternate.sqlite3')
        self.write_turn(alternate)
        with self.assertRaisesRegex(ValueError, 'replacement'):
            observe(alternate, self.tok, **first)
        self.write_turn(self.path)
        second = self.issue(**first)
        with EventLedger.open(self.path) as ledger:
            ledger.connection.execute('DELETE FROM events WHERE seq>2')
            ledger.connection.execute('UPDATE ledger_meta SET head_hash=(SELECT event_hash FROM events WHERE seq=2)')
            ledger.connection.commit()
        self.assertEqual(observe(self.path, self.tok, **first)[1], 0)
        with self.assertRaisesRegex(ValueError, 'Rollback'):
            observe(self.path, self.tok, **second)

    def test_sequence_number_gap_is_detected(self):
        initial = self.issue()
        with EventLedger.open(self.path) as ledger:
            ledger.connection.execute('UPDATE events SET seq=8 WHERE seq=2')
            ledger.connection.commit()
        with self.assertRaisesRegex(ValueError, 'sequence'):
            observe(self.path, self.tok, **initial)

    def test_journal_scope_and_legacy_extension(self):
        journal = self.path.with_suffix('.jsonl')
        store = ValueExperienceStore(journal)
        key = store.record_experience('question', 'answer')
        previous = self.issue(journal=journal)
        with self.assertRaisesRegex(ValueError, 'scope'):
            observe(self.path, self.tok, **previous)
        store.record_outcome(key, 'unknown', source='runtime')
        with self.assertRaisesRegex(ValueError, 'Unwitnessed'):
            observe(self.path, self.tok, journal=journal, **previous)

    def test_witnessed_append_and_exact_journal_bytes(self):
        journal = self.path.with_suffix('.jsonl')
        ref = self.write_turn(self.path)
        store = ValueExperienceStore(journal)
        key = store.record_experience('q', 'final', provenance_route='off', generation_event_hash=ref)
        prior = self.issue(journal=journal)
        hooked = ValueExperienceStore(journal, before_append=lambda e: witness_value(self.path, journal, e))
        hooked.record_outcome(key, 'unknown', source='runtime')
        self.assertEqual(observe(self.path, self.tok, journal=journal, **prior)[1], 1)
        latest = self.issue(journal=journal, **prior)
        lines = journal.read_bytes().splitlines(keepends=True)
        journal.write_bytes(lines[0]+b' '+lines[1])
        with self.assertRaisesRegex(ValueError, 'bytes changed'):
            observe(self.path, self.tok, journal=journal, **latest)

    def test_frozen_probe_json_round_trip_rejects_changed_reason(self):
        record = dict(index=1, ended=False, answered=False, rows=[], reason='repeated_value')
        plans = [(None, None, None, None, record)]
        result = dict(cases=[record], summary=study.summarize([record]),
                      checks=[dict(method='parallel', mismatch=None, parallel_differences=[])])
        restored = json.loads(json.dumps(result))
        verify_rows(restored, plans)
        restored['summary']['excluded'][0][1] = 'other'
        with self.assertRaisesRegex(ValueError, 'summary'):
            verify_rows(restored, plans)
