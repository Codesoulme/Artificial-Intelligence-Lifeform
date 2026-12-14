from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import torch
from torch.nn import functional as F

from spora.durable import RevisionConflict
from spora.research_open_vocab_dialogue import read_tokens
from spora.research_open_vocab_history import OpenVocabularyHistory
from spora.research_open_vocab_journal import JournalOpenVocabularyStore
from spora.research_open_vocab_offers import OpenVocabularyOffers
from spora.research_open_vocab_store import OpenVocabularyStore, parse_statement
from spora.temporal import TemporalConfig, TemporalSPORA


class OrthogonalVocabulary:
    eos = 0

    def encode(self, ids, slots):
        sparse = torch.zeros(slots, 64)
        sparse[:len(ids) + 1] = torch.eye(64)[ids + [self.eos]]
        return sparse

    def scores(self, vectors):
        return F.normalize(vectors, dim=-1)


def tiny_temporal_model():
    torch.set_num_threads(2)
    torch.manual_seed(55)
    return TemporalSPORA(TemporalConfig(width=32, layers=2, heads=2, memory_layers=(0, 1),
                                       memory_width=64, history_writer='rls', time_count=2,
                                       current_address='orthogonal')).eval()


class OpenVocabularyStoreTests(unittest.TestCase):
    def setUp(self):
        self.model = tiny_temporal_model()
        self.vocab = OrthogonalVocabulary()
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'memory.sqlite3'
        self.one = self.open().create(4)

    def open(self):
        return OpenVocabularyStore(self.path, self.model, self.vocab, {'base': 'example'}, 11)

    def test_correction_and_multi_field_history_survive_reopen(self):
        drink = self.one.register('卓听兰', 'drink')['key']
        work = self.one.register('卓听兰', 'work')['key']
        self.assertNotEqual(drink, work)
        self.one.write('卓听兰', 'drink', [1, 2], correction=False)
        self.one.write('卓听兰', 'work', [3, 4], correction=False)
        corrected = self.one.write('卓听兰', 'drink', [5], correction=True)
        self.assertEqual(corrected['event'], 2)
        other = self.open().reload()
        self.assertEqual(read_tokens(other.state, self.vocab, drink, None), (5,))
        self.assertEqual(read_tokens(other.state, self.vocab, drink, 0), (1, 2))
        self.assertEqual(read_tokens(other.state, self.vocab, work, None), (3, 4))
        before = other.revision
        self.assertEqual(other.write('卓听兰', 'drink', [5], correction=True)['status'], 'unchanged')
        self.assertEqual(other.revision, before)
        with self.assertRaises(ValueError):
            other.write('卓听兰', 'drink', [6], correction=False)

    def test_pending_offers_follow_their_own_records_across_sessions(self):
        drink = self.one.register('卓听兰', 'drink')['key']
        work = self.one.register('卓听兰', 'work')['key']
        self.one.write('卓听兰', 'drink', [1], correction=False)
        self.one.write('卓听兰', 'work', [2], correction=False)
        offers = OpenVocabularyOffers(self.one)
        old = offers.propose('卓听兰', 'drink', [3], turn=1, valid_through=5)
        current = offers.propose('卓听兰', 'drink', [4], turn=2, valid_through=5)
        stale_work = offers.propose('卓听兰', 'work', [5], turn=2, valid_through=5)
        self.assertEqual(offers.confirm(old, scope=old.scope, turn=3, authorized=True), ('superseded', None))
        self.assertEqual(offers.confirm(current, scope=stale_work.scope, turn=3, authorized=True), ('wrong_scope', None))
        self.assertEqual(offers.confirm(current, scope=current.scope, turn=3, authorized=False), ('held', None))
        other = self.open().reload()
        other.write('卓听兰', 'work', [6], correction=True)
        self.assertEqual(offers.confirm(stale_work, scope=stale_work.scope, turn=4, authorized=True),
                         ('revision_changed', None))
        self.assertEqual(offers.confirm(current, scope=current.scope, turn=4, authorized=True)[0], 'committed')
        self.assertEqual(offers.confirm(current, scope=current.scope, turn=5, authorized=True), ('closed', None))
        restored = self.open().reload()
        self.assertEqual(read_tokens(restored.state, self.vocab, drink, 0), (1,))
        self.assertEqual(read_tokens(restored.state, self.vocab, drink, None), (4,))
        self.assertEqual(read_tokens(restored.state, self.vocab, work, None), (6,))

    def test_pending_offer_does_not_accept_a_reverted_value_as_the_old_revision(self):
        key = self.one.register('卓听兰', 'drink')['key']
        self.one.write('卓听兰', 'drink', [1], correction=False)
        offers = OpenVocabularyOffers(self.one)
        draft = offers.propose('卓听兰', 'drink', [3], turn=1, valid_through=4)
        other = self.open().reload()
        other.write('卓听兰', 'drink', [2], correction=True)
        other.write('卓听兰', 'drink', [1], correction=True)
        self.assertEqual(offers.confirm(draft, scope=draft.scope, turn=2, authorized=True), ('revision_changed', None))
        self.assertEqual(read_tokens(self.one.state, self.vocab, key, None), (1,))
        self.assertEqual(len(self.one.version_events()[key]), 3)

    def test_pending_alternatives_commit_only_the_selected_option(self):
        key = self.one.register('卓听兰', 'drink')['key']
        self.one.register('卓听兰', 'work')
        offers = OpenVocabularyOffers(self.one)
        expired = offers.propose('卓听兰', 'work', [6], turn=1, valid_through=2)
        handle = offers.propose_options('卓听兰', 'drink', ([3], [4]), turn=1, valid_through=5)
        self.assertEqual([(row.option, row.tokens) for row in offers.open_options(turn=3)], [(0, (3,)), (1, (4,))])
        before = self.one.revision
        self.assertEqual(offers.confirm(expired, scope=expired.scope, turn=3, authorized=True), ('expired', None))
        self.assertEqual(offers.confirm(handle, scope=handle.scope, turn=3, authorized=True), ('unbound_option', None))
        self.assertEqual(offers.confirm(handle, scope=handle.scope, turn=3, authorized=True, option=True),
                         ('wrong_option', None))
        self.assertEqual(self.one.revision, before)
        self.assertEqual(offers.confirm(handle, scope=handle.scope, turn=4, authorized=True, option=1)[0], 'committed')
        self.assertEqual(offers.open_options(turn=5), ())
        self.assertEqual(read_tokens(self.open().reload().state, self.vocab, key, None), (4,))

    def test_reply_binds_to_the_displayed_option_with_other_offers_pending(self):
        drink = self.one.register('卓听兰', 'drink')['key']
        place = self.one.register('卓听兰', 'place')['key']
        self.one.write('卓听兰', 'drink', [1], correction=False)
        self.one.write('卓听兰', 'place', [2], correction=False)
        offers = OpenVocabularyOffers(self.one)
        first = offers.propose_options('卓听兰', 'drink', ([3], [4]), turn=1, valid_through=8)
        second = offers.propose('卓听兰', 'place', [5], turn=1, valid_through=8)
        revision = self.one.revision
        self.assertEqual(offers.confirm_presented(turn=2, authorized=True), ('unbound_presentation', None))
        self.assertEqual(self.one.revision, revision)
        candidate = next(item for item in offers.open_options(turn=2)
                         if item.proposal == first and item.option == 1)
        offers.present(candidate, turn=2)
        self.assertEqual(offers.confirm_presented(turn=2, authorized=True), ('not_reply_turn', None))
        self.assertEqual(offers.confirm_presented(turn=3, authorized=True, scope=second.scope),
                         ('wrong_presentation_scope', None))
        self.assertEqual(offers.confirm_presented(turn=3, authorized=True, scope=first.scope)[0], 'committed')
        self.assertEqual(offers.confirm_presented(turn=3, authorized=True), ('unbound_presentation', None))
        self.assertEqual([item.proposal for item in offers.open_options(turn=3)], [second])
        restored = self.open().reload()
        self.assertEqual(read_tokens(restored.state, self.vocab, drink, None), (4,))
        self.assertEqual(read_tokens(restored.state, self.vocab, place, None), (2,))

    def test_displayed_option_expires_or_fails_after_a_proposal_replacement(self):
        key = self.one.register('卓听兰', 'drink')['key']
        self.one.write('卓听兰', 'drink', [1], correction=False)
        offers = OpenVocabularyOffers(self.one)
        revision = self.one.revision
        offers.propose('卓听兰', 'drink', [2], turn=1, valid_through=10)
        shown, = offers.open_options(turn=1)
        offers.present(shown, turn=1)
        offers.propose('卓听兰', 'drink', [3], turn=2, valid_through=10)
        self.assertEqual(offers.confirm_presented(turn=2, authorized=True), ('superseded', None))
        with self.assertRaises(ValueError):
            offers.present(shown, turn=2)
        current, = offers.open_options(turn=2)
        offers.present(current, turn=2)
        self.assertEqual(offers.confirm_presented(turn=4, authorized=True), ('presentation_expired', None))
        offers.present(current, turn=4)
        self.assertEqual(offers.confirm_presented(turn=5, authorized=False), ('held', None))
        self.assertEqual(offers.confirm_presented(turn=5, authorized=True), ('unbound_presentation', None))
        self.assertEqual(self.one.revision, revision)
        self.assertEqual(read_tokens(self.one.state, self.vocab, key, None), (1,))

    def test_failed_transaction_and_stale_session(self):
        key = self.one.register('卓听兰', 'drink')['key']
        self.one.write('卓听兰', 'drink', [1], correction=False)
        copy = self.open().reload()

        def fail():
            raise RuntimeError('staged write')

        with self.assertRaisesRegex(RuntimeError, 'staged write'):
            copy.write('卓听兰', 'drink', [2], correction=True, hook=fail)
        other = self.open().reload()
        self.assertEqual(other.revision, self.one.revision)
        self.assertEqual(read_tokens(other.state, self.vocab, key, None), (1,))
        copy.write('卓听兰', 'drink', [3], correction=True)
        with self.assertRaises(RevisionConflict):
            self.one.write('卓听兰', 'drink', [4], correction=True)

    def test_parse_bounded_writes(self):
        self.assertEqual(parse_statement('卓听兰的岗位改为旧塔巡检员', correction=True),
                         ('卓听兰', 'work', '旧塔巡检员'))
        for statement in ('卓听兰的岗位可能是旧塔巡检员', '卓听兰的岗位是旧塔巡检员吗？',
                          '卓听兰的岗位不是旧塔巡检员', '卓听兰的岗位改为旧塔巡检员'):
            with self.assertRaises(ValueError):
                parse_statement(statement, correction=False)

    def test_verified_histories_cross_the_legacy_scan_limit(self):
        key = self.one.register('卓听兰', 'drink')['key']
        for index in range(18):
            self.one.write('卓听兰', 'drink', [index + 1], correction=index > 0)
        reopened = self.open().reload()
        self.assertEqual(reopened.version_events()[key], list(range(18)))
        self.assertEqual(read_tokens(reopened.state, self.vocab, key, 16), (17,))

    def test_raw_import_with_duplicate_does_not_claim_verified_versions(self):
        source = OpenVocabularyHistory(self.model, 4)
        source.write(0, self.vocab.encode([3], 4))
        source.write(0, self.vocab.encode([3], 4))
        path = self.path.with_name('legacy.sqlite3')
        other = OpenVocabularyStore(path, self.model, self.vocab, {'base': 'example'}, 11)
        other.create(4, state=source, registry=[dict(key=0, name='卓听兰', field='drink')])
        self.assertIsNone(other.reload().version_events())

    def test_old_distinct_history_is_verified_when_opened(self):
        source = OpenVocabularyHistory(self.model, 4)
        for value in (3, 4, 3):
            source.write(0, self.vocab.encode([value], 4))
        path = self.path.with_name('old.sqlite3')
        other = OpenVocabularyStore(path, self.model, self.vocab, {'base': 'example'}, 11)
        other.create(4, state=source, registry=[dict(key=0, name='卓听兰', field='drink')])
        before = path.read_bytes()
        self.assertEqual(other.reload().version_events(), {0: [0, 1, 2]})
        self.assertEqual(path.read_bytes(), before)


class JournalOpenVocabularyStoreTests(OpenVocabularyStoreTests):
    def open(self):
        return JournalOpenVocabularyStore(self.path, self.model, self.vocab, {'base': 'example'}, 11)

    def test_tail_replay_and_sealing_are_atomic(self):
        key = self.one.register('卓听兰', 'drink')['key']
        first = self.one.write('卓听兰', 'drink', [1], correction=False)
        self.assertEqual(first['journal_entries'], 1)
        self.assertEqual(first['tensor_bytes_written'], 4 * 64 * 4)
        self.assertTrue(torch.equal(self.open().reload().state.current, self.one.state.current))
        rev, digest = self.one.revision, dict(self.one.digests)

        def fail():
            raise RuntimeError('checkpoint before commit')

        with self.assertRaisesRegex(RuntimeError, 'checkpoint'):
            self.one.write('卓听兰', 'drink', [2], correction=True, hook=fail)
        stale = self.open().reload()
        self.assertEqual((stale.revision, stale.digests, list(stale.tail)), (rev, digest, [0]))
        self.assertEqual(read_tokens(stale.state, self.vocab, key, None), (1,))
        sealed = self.one.write('卓听兰', 'drink', [2], correction=True)
        self.assertEqual(sealed['journal_entries'], 0)
        self.one.write('卓听兰', 'drink', [3], correction=True)
        loaded = self.open().reload()
        self.assertEqual(list(loaded.tail), [2])
        self.assertEqual(len(loaded.base_state.owners), 2)
        self.assertEqual(read_tokens(loaded.state, self.vocab, key, None), (3,))
        self.assertTrue(torch.equal(loaded.state.current, self.one.state.current))
        for (left, inverse), (right, precision) in zip(loaded.state.pages, self.one.state.pages, strict=True):
            self.assertTrue(torch.equal(left, right))
            self.assertTrue(torch.equal(inverse, precision))

    def test_process_exit_before_and_after_sealing(self):
        key = self.one.register('卓听兰', 'drink')['key']
        self.one.write('卓听兰', 'drink', [1], correction=False)
        child = """
import os
import sys
from tests.test_research_open_vocab_store import OrthogonalVocabulary, tiny_temporal_model
from spora.research_open_vocab_journal import JournalOpenVocabularyStore

store = JournalOpenVocabularyStore(sys.argv[1], tiny_temporal_model(), OrthogonalVocabulary(), {'base': 'example'}, 11).reload()
def terminate():
    os._exit(73)
store.write('卓听兰', 'drink', [2], correction=True, hook=terminate if sys.argv[2] == 'before' else None)
terminate()
"""
        before = subprocess.run([sys.executable, '-c', child, str(self.path), 'before'], check=False, timeout=50)
        self.assertEqual(before.returncode, 73)
        recovered = self.open().reload()
        self.assertEqual(read_tokens(recovered.state, self.vocab, key, None), (1,))
        self.assertEqual(list(recovered.tail), [0])
        after = subprocess.run([sys.executable, '-c', child, str(self.path), 'after'], check=False, timeout=50)
        self.assertEqual(after.returncode, 73)
        recovered.reload()
        self.assertEqual(read_tokens(recovered.state, self.vocab, key, None), (2,))
        self.assertEqual(read_tokens(recovered.state, self.vocab, key, 0), (1,))
        self.assertFalse(recovered.tail)
