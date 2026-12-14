from copy import deepcopy
from dataclasses import asdict, replace
import json
import unittest

from scripts import audit_spora_feedback_permission as audit
from spora import research_feedback_permission as permission
from spora.value_experience import ValueExperienceStore
from tests import test_spora_generation_trace as traces
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


class PermissionTests(unittest.TestCase):
    def setUp(self):
        fixture = traces.GenerationTraceTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.tok = fixture.tok
        self.store, self.experience = fixture.witnessed(legacy=True)
        fixture.path = fixture.path.rename(self.store.path.with_suffix('.generation.sqlite3'))
        self.key = Ed25519PrivateKey.generate()
        self.public = self.key.public_key()
        self.entries = []

    def read(self):
        self.snapshot, self.index = audit.verified_index(self.store.path, self.tok)
        return list(self.index.values())

    def add(self, evidence, scope='preference', action='allow', previous=None):
        body = permission.statement(evidence, scope, action, parent=self.head(), previous=previous)
        self.entries.append(permission.sign(body, self.key))
        return self.head()

    def head(self):
        return permission.fingerprint(self.entries[-1]) if self.entries else ''

    def replay(self):
        return permission.replay(self.index, self.entries, trusted_key=self.public, expected_head=self.head())

    def test_no_legacy_backfill_and_no_implicit_grant(self):
        old = self.store.path.with_name('old.jsonl')
        key = ValueExperienceStore(old).record_experience('q', 'answer')
        ValueExperienceStore(old).record_feedback(key, '谢谢')
        report = audit.audit(old)
        self.assertEqual((report['missing_generation'], report['feedback'], report['permitted']), (1, 1, 0))
        self.assertFalse(old.with_suffix('.generation.sqlite3').exists())
        with self.assertRaisesRegex(ValueError, 'Missing generation'):
            audit.audit(old, expected_head='missing')
        self.store.record_feedback(self.experience, '谢谢')
        self.store.record_candidate_choice(self.experience, ['final', 'draft'], 1)
        report = audit.audit(self.store.path, self.tok)
        self.assertEqual((report['choices'], report['witnessed'], report['permitted']), (1, 1, 0))
        self.assertNotIn('谢谢', json.dumps(report, ensure_ascii=False))

    def test_replacement_suspends_old_even_before_new_approval(self):
        self.store.record_feedback(self.experience, '很好')
        old, = self.read()
        a = self.add(old)
        self.assertEqual(list(self.replay()), [a])
        self.store.record_feedback(self.experience, '不对，测试修订')
        _, new = self.read()
        self.assertFalse(self.replay())
        b = self.add(new, 'correction', 'replace', a)
        self.assertEqual(list(self.replay()), [b])
        self.add(new, 'correction', 'withdraw', b)
        self.assertFalse(self.replay())
        self.add(old)
        with self.assertRaisesRegex(ValueError, 'superseded'):
            self.replay()

    def test_outcome_and_feedback_are_independent_but_joint_support_expires(self):
        self.store.record_feedback(self.experience, '很好')
        self.store.record_outcome(self.experience, 'failure', source='user', text='did not work')
        a, b = self.read()
        pa = self.add(a)
        pb = self.add(b, 'outcome')
        links = [(pa, a.observation, 'preference'), (pb, b.observation, 'outcome')]
        self.assertTrue(permission.supported(self.replay(), links))
        self.assertFalse(permission.supported(self.replay(), iter([])))
        self.assertFalse(permission.supported(self.replay(), [(pa, a.observation, 'correction')]))
        self.add(a, 'preference', 'withdraw', pa)
        self.assertFalse(permission.supported(self.replay(), links))
        self.assertTrue(permission.supported(self.replay(), links[1:]))
        self.store.record_outcome(self.experience, 'unknown', source='runtime')
        self.read()
        self.assertFalse(self.replay())

    def test_automatic_and_unknown_results_cannot_be_authorized(self):
        for source, result in [('runtime', 'success'), ('project_review_v1', 'success'), ('user', 'unknown')]:
            self.store.record_outcome(self.experience, result, text='not an attestation', source=source)
        for row in self.read():
            with self.assertRaisesRegex(ValueError, 'reviewable'):
                self.add(row, 'outcome')

    def test_wrong_key_mixed_scopes_rewritten_and_truncated_decisions(self):
        self.store.record_feedback(self.experience, '很好')
        evidence, = self.read()
        with self.assertRaisesRegex(ValueError, 'scope'):
            self.add(evidence, 'outcome')
        pin = self.add(evidence)
        with self.assertRaisesRegex(ValueError, 'Untrusted'):
            permission.replay(self.index, self.entries, trusted_key=Ed25519PrivateKey.generate().public_key(),
                              expected_head=pin)
        with self.assertRaisesRegex(ValueError, 'head'):
            permission.replay(self.index, [], trusted_key=self.public, expected_head=pin)
        altered = deepcopy(self.entries)
        altered[0]['body']['scope'] = 'correction'
        with self.assertRaisesRegex(ValueError, 'Untrusted'):
            permission.replay(self.index, altered, trusted_key=self.public, expected_head=pin)
        self.add(evidence, 'correction', 'withdraw', pin)
        with self.assertRaisesRegex(ValueError, 'withdrawal'):
            self.replay()

    def test_even_a_signed_mismatch_is_rejected(self):
        self.store.record_feedback(self.experience, '很好')
        evidence, = self.read()
        self.assertNotIn('很好', str(asdict(evidence)))
        for field in ('experience', 'generation', 'experience_digest', 'observation_digest', 'observation'):
            self.entries.clear()
            self.add(replace(evidence, **{field: 'different'}))
            with self.assertRaises(ValueError):
                self.replay()

    def test_replay_requires_two_heads_and_handles_reopened_journal(self):
        self.store.record_feedback(self.experience, '很好')
        evidence, = self.read()
        head = self.add(evidence)
        with self.assertRaisesRegex(ValueError, 'independent pins'):
            audit.audit(self.store.path, self.tok, decisions=self.entries)
        options = dict(decisions=json.loads(json.dumps(self.entries)), trusted_key=self.public,
                       expected_head=self.snapshot['head_hash'], decision_head=head)
        self.assertEqual(audit.audit(self.store.path, self.tok, **options)['scopes'], {'preference': 1})
        self.store.record_feedback(self.experience, '不对')
        with self.assertRaisesRegex(ValueError, 'head'):
            audit.audit(self.store.path, self.tok, **options)
        self.read()
        options['expected_head'] = self.snapshot['head_hash']
        self.assertEqual(audit.audit(self.store.path, self.tok, **options)['permitted'], 0)

    def test_cannot_replace_live_journal_or_witness(self):
        self.store.record_feedback(self.experience, '很好')
        self.read()
        with traces.EventLedger.open(self.store.path.with_suffix('.generation.sqlite3')) as ledger:
            events = ledger.events()
        events[-1]['payload']['sha256'] = 'substitute'
        with self.assertRaisesRegex(ValueError, 'Witness'):
            permission.evidence_index(self.store.path.read_bytes(), self.snapshot, events)
        with self.assertRaisesRegex(ValueError, 'snapshot'):
            permission.evidence_index(b'', self.snapshot, events)
