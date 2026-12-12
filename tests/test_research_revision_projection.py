import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from spora.research_learned_revision_state import LearnedRevisionState
from spora.research_revision_projection import build_projection, load_projection, save_projection
from spora.research_revision_spans import RevisionSpan
from spora.research_revision_state import RevisionState
from spora.research_source_receipt import (
    create_ed25519_receipt, create_receipt, load_or_create_ed25519_keypair,
    load_or_create_receipt_key, verify_receipt,
)


class CharacterTokenizer:
    def __init__(self, text):
        self.vocab = {character: index for index, character in enumerate(dict.fromkeys(text))}

    def encode(self, text, add_special_tokens=False):
        if add_special_tokens:
            raise ValueError('Test tokenizer has no special tokens')
        return [self.vocab[character] for character in text]


class RevisionProjectionTests(unittest.TestCase):
    def test_projection_reconstructs_and_updates_bindings(self):
        roles = {'核对': '甲', '记录': '乙'}
        holders = {'指南': '丙', '雨伞': '丁'}
        lenders = {'指南': '甲', '雨伞': '乙'}
        tokenizer = CharacterTokenizer('核对记录指南雨伞甲乙丙丁')
        embedding = torch.eye(len(tokenizer.vocab))
        projection, _, _ = build_projection(embedding, tokenizer, roles, holders, lenders)

        for key, expected in roles.items():
            query = embedding[torch.tensor(tokenizer.encode(key))].mean(0)
            actual, confidence = projection.read_label(projection.role_bank, query)
            self.assertEqual(actual, expected)
            self.assertGreater(confidence, .99)
        for key, expected in holders.items():
            query = embedding[torch.tensor(tokenizer.encode(key))].mean(0)
            actual, confidence = projection.read_label(projection.holder_bank, query)
            self.assertEqual(actual, expected)
            self.assertGreater(confidence, .99)
        for key, expected in lenders.items():
            query = embedding[torch.tensor(tokenizer.encode(key))].mean(0)
            actual, confidence = projection.read_label(projection.lender_bank, query)
            self.assertEqual(actual, expected)
            self.assertGreater(confidence, .99)

        with TemporaryDirectory() as directory:
            path = Path(directory) / 'associations.pt'
            save_projection(projection, path)
            restored = load_projection(path)
            query = embedding[torch.tensor(tokenizer.encode('核对'))].mean(0)
            self.assertEqual(restored.read_label(restored.role_bank, query)[0], '甲')

        updated, _, _ = build_projection(
            embedding, tokenizer, {'核对': '乙', '记录': '甲'}, holders, lenders,
        )
        query = embedding[torch.tensor(tokenizer.encode('核对'))].mean(0)
        self.assertEqual(updated.read_label(updated.role_bank, query)[0], '乙')

    def test_projection_reads_current_and_original_object_locations(self):
        tokenizer = CharacterTokenizer('蓝伞门边车里')
        embedding = torch.eye(len(tokenizer.vocab))
        projection, _, _ = build_projection(
            embedding,
            tokenizer,
            {},
            {},
            locations={'蓝伞': '车里'},
            location_origins={'蓝伞': '门边'},
        )
        query = embedding[torch.tensor(tokenizer.encode('蓝伞'))].mean(0)
        current, current_confidence = projection.read_label(
            projection.location_bank,
            query,
        )
        origin, origin_confidence = projection.read_label(
            projection.location_origin_bank,
            query,
        )
        self.assertEqual((current, origin), ('车里', '门边'))
        self.assertGreater(current_confidence, .99)
        self.assertGreater(origin_confidence, .99)
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'locations.pt'
            save_projection(projection, path)
            restored = load_projection(path)
            self.assertEqual(
                restored.read_label(restored.location_origin_bank, query)[0],
                '门边',
            )

    def test_tensor_primary_answers_location_queries(self):
        tokenizer = CharacterTokenizer('蓝伞门边车里')
        embedding = torch.eye(len(tokenizer.vocab))
        state = RevisionState(
            locations={'蓝伞': '车里'},
            location_history={'蓝伞': ['门边', '车里']},
            location_focus='蓝伞',
        )
        with TemporaryDirectory() as directory:
            learned = LearnedRevisionState(
                state,
                None,
                None,
                None,
                state_path=Path(directory) / 'state.json',
                head_sha256='a' * 64,
                association_path=Path(directory) / 'locations.pt',
                embedding=embedding,
                tokenizer=tokenizer,
                tensor_primary=True,
            )
            learned._rebuild_associations()
            self.assertEqual(learned.answer('现在蓝伞在哪里？'), '车里。')
            self.assertEqual(
                learned.answer('如果那里没有，回哪里找？'),
                '门边。',
            )

    def test_tensor_primary_answers_from_low_rank_banks(self):
        tokenizer = CharacterTokenizer('核对记录指南雨伞甲乙丙丁')
        embedding = torch.eye(len(tokenizer.vocab))
        state = RevisionState(
            roles={'核对': '甲', '记录': '乙'},
            holders={'指南': '丙', '雨伞': '丁'},
            lenders={'指南': '甲', '雨伞': '乙'},
            names={'甲', '乙', '丙', '丁'},
            role_focus='甲',
            holder_focus='丁',
        )
        with TemporaryDirectory() as directory:
            key_path = Path(directory) / 'receipt.key'
            first_key = load_or_create_receipt_key(key_path)
            self.assertEqual(first_key, load_or_create_receipt_key(key_path))
            self.assertEqual(len(first_key), 32)
            learned = LearnedRevisionState(
                state, None, None, None, embedding=embedding, tokenizer=tokenizer,
                association_path=Path(directory) / 'associations.pt', tensor_primary=True,
            )
            learned._rebuild_associations()
            self.assertEqual(learned.answer('甲现在负责什么？'), '甲核对。')
            self.assertEqual(learned.answer('谁负责什么？'), '甲核对，乙记录。')
            self.assertEqual(learned.answer('谁拿着雨伞？'), '丁。')
            self.assertEqual(learned.answer('雨伞是谁借出的？'), '乙。')

    def test_profiles_are_isolated_and_tensor_undo_restores_old_binding(self):
        tokenizer = CharacterTokenizer('核对记录甲乙')
        embedding = torch.eye(len(tokenizer.vocab))
        with TemporaryDirectory() as directory:
            root = Path(directory)
            profiles = []
            for name, person in (('a', '甲'), ('b', '乙')):
                state = RevisionState(roles={'核对': person}, names={'甲', '乙'},
                                      role_focus=person)
                learned = LearnedRevisionState(
                    state, None, None, None, state_path=root / f'{name}.json',
                    head_sha256=name * 64, embedding=embedding, tokenizer=tokenizer,
                    association_path=root / f'{name}-associations.pt', tensor_primary=True,
                )
                learned._rebuild_associations()
                learned._save()
                profiles.append(learned)
            self.assertEqual(profiles[0].answer('谁负责什么？'), '甲核对。')
            self.assertEqual(profiles[1].answer('谁负责什么？'), '乙核对。')

            state = profiles[0].state
            state.history.append(state.snapshot())
            state.roles['核对'] = '乙'
            profiles[0]._rebuild_associations()
            self.assertEqual(profiles[0].answer('谁负责什么？'), '乙核对。')
            self.assertTrue(state.undo())
            profiles[0]._rebuild_associations()
            self.assertEqual(profiles[0].answer('谁负责什么？'), '甲核对。')

    def test_interleaved_profiles_keep_history_and_tensor_isolated(self):
        tokenizer = CharacterTokenizer('核对甲乙丙丁')
        embedding = torch.eye(len(tokenizer.vocab))
        with TemporaryDirectory() as directory:
            root = Path(directory)
            profiles = []
            for name, person in (('a', '甲'), ('b', '乙')):
                profiles.append(LearnedRevisionState(
                    RevisionState(roles={'核对': person}, names={'甲', '乙', '丙', '丁'},
                                  role_focus=person),
                    None, None, None, state_path=root / f'{name}.json',
                    head_sha256=name * 64, embedding=embedding, tokenizer=tokenizer,
                    association_path=root / f'{name}-associations.pt', tensor_primary=True,
                ))

            for profile, updates in zip(
                profiles,
                (('丙', '丁'), ('丁', '丙')),
                strict=True,
            ):
                for person in updates:
                    profile.state.history.append(profile.state.snapshot())
                    profile.state.history = profile.state.history[-8:]
                    profile.state.roles['核对'] = person
                    profile.state.role_focus = person
                    profile._rebuild_associations()
                    profile._save()

            self.assertEqual(profiles[0].answer('谁负责什么？'), '丁核对。')
            self.assertEqual(profiles[1].answer('谁负责什么？'), '丙核对。')

            restored = []
            for name in ('a', 'b'):
                restored.append(LearnedRevisionState(
                    RevisionState(), None, None, None, state_path=root / f'{name}.json',
                    head_sha256=name * 64, embedding=embedding, tokenizer=tokenizer,
                    association_path=root / f'{name}-associations.pt', tensor_primary=True,
                ))
            self.assertEqual(restored[0].answer('谁负责什么？'), '丁核对。')
            self.assertEqual(restored[1].answer('谁负责什么？'), '丙核对。')

            self.assertTrue(restored[0].state.undo())
            restored[0]._rebuild_associations()
            self.assertEqual(restored[0].answer('谁负责什么？'), '丙核对。')
            self.assertEqual(restored[1].answer('谁负责什么？'), '丙核对。')

    def test_tensor_history_can_undo_multiple_persisted_updates(self):
        tokenizer = CharacterTokenizer('核对甲乙丙丁')
        embedding = torch.eye(len(tokenizer.vocab))
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'profile.json'
            profile = LearnedRevisionState(
                RevisionState(roles={'核对': '甲'}, names={'甲', '乙', '丙', '丁'},
                              role_focus='甲'),
                None, None, None, state_path=path, head_sha256='a' * 64,
                embedding=embedding, tokenizer=tokenizer,
                association_path=Path(directory) / 'profile-associations.pt',
                tensor_primary=True,
            )
            for person in ('乙', '丙', '丁'):
                profile.state.history.append(profile.state.snapshot())
                profile.state.roles['核对'] = person
                profile.state.role_focus = person
                profile._rebuild_associations()
                profile._save()

            restored = LearnedRevisionState(
                RevisionState(), None, None, None, state_path=path,
                head_sha256='a' * 64, embedding=embedding, tokenizer=tokenizer,
                association_path=Path(directory) / 'profile-associations.pt',
                tensor_primary=True,
            )
            for expected in ('丙', '乙', '甲'):
                self.assertTrue(restored.state.undo())
                restored._rebuild_associations()
                self.assertEqual(restored.answer('谁负责什么？'), f'{expected}核对。')

    def test_provenance_tensor_uses_separate_source_and_time_codebooks(self):
        tokenizer = CharacterTokenizer(
            '物品雨伞米乐闻舟第1次更新你在中告诉我的:itemrole'
        )
        embedding = torch.eye(len(tokenizer.vocab))
        state = RevisionState()
        state.observe('米乐把雨伞借给闻舟。')
        with TemporaryDirectory() as directory:
            root = Path(directory)
            learned = LearnedRevisionState(
                state, None, None, None,
                state_path=root / 'state.json', head_sha256='a' * 64,
                association_path=root / 'associations.pt',
                provenance_path=root / 'provenance.pt',
                embedding=embedding, tokenizer=tokenizer, tensor_primary=True,
            )
            self.assertIsNotNone(learned.provenance_projection)
            self.assertEqual(learned.answer('雨伞是什么时候更新的？'), '第1次更新。')
            self.assertEqual(
                learned.answer('这条记忆来自哪里？'),
                '你在第1次更新中告诉我的。',
            )
            learned._save()

            restored = LearnedRevisionState(
                RevisionState(), None, None, None,
                state_path=root / 'state.json', head_sha256='a' * 64,
                association_path=root / 'associations.pt',
                provenance_path=root / 'provenance.pt',
                embedding=embedding, tokenizer=tokenizer, tensor_primary=True,
            )
            self.assertEqual(len(restored.state.events), 1)
            self.assertEqual(restored.answer('雨伞是什么时候更新的？'), '第1次更新。')
            self.assertEqual(
                restored.answer('这条记忆来自哪里？'),
                '你在第1次更新中告诉我的。',
            )

    def test_stale_writer_reloads_latest_revision_under_lock(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            state_path = root / 'state.json'
            first = LearnedRevisionState(
                RevisionState(), None, None, None,
                state_path=state_path, head_sha256='a' * 64,
            )
            first._save()
            second = LearnedRevisionState(
                RevisionState(), None, None, None,
                state_path=state_path, head_sha256='a' * 64,
            )

            role_text = '赵晴负责签到。'
            first._apply_spans(role_text, [
                RevisionSpan('person', 0, 2),
                RevisionSpan('trigger', 2, 4),
                RevisionSpan('task', 4, 6),
            ])
            first.answer('占位')
            transfer_text = '米乐把雨伞借给闻舟。'
            second._apply_spans(transfer_text, [
                RevisionSpan('person', 0, 2),
                RevisionSpan('item', 3, 5),
                RevisionSpan('trigger', 5, 7),
                RevisionSpan('person', 7, 9),
            ])

            self.assertEqual(first.answer('雨伞现在谁拿着？'), '闻舟。')
            self.assertEqual(first.answer('赵晴现在负责什么？'), '赵晴签到。')
            restored = LearnedRevisionState(
                RevisionState(), None, None, None,
                state_path=state_path, head_sha256='a' * 64,
            )
            self.assertEqual(restored.revision, 3)
            self.assertEqual(restored.answer('雨伞现在谁拿着？'), '闻舟。')
            self.assertEqual(restored.answer('赵晴现在负责什么？'), '赵晴签到。')
            self.assertTrue((root / 'state.json.lock').exists())

    def test_conflict_survives_restart_and_requires_choice(self):
        with TemporaryDirectory() as directory:
            state_path = Path(directory) / 'state.json'
            state = RevisionState()
            state.observe('赵晴负责签到。')
            state.observe('苏瑶负责签到。')
            learned = LearnedRevisionState(
                state, None, None, None,
                state_path=state_path, head_sha256='a' * 64,
            )
            learned._save()
            restored = LearnedRevisionState(
                RevisionState(), None, None, None,
                state_path=state_path, head_sha256='a' * 64,
            )
            self.assertIn('role:签到', restored.state.conflicts)
            self.assertEqual(
                restored.answer('现在谁负责签到？'),
                '签到由赵晴还是苏瑶负责？',
            )

    def test_external_source_is_queued_and_confirmed_across_restart(self):
        with TemporaryDirectory() as directory:
            state_path = Path(directory) / 'state.json'
            learned = LearnedRevisionState(
                RevisionState(), None, None, None,
                state_path=state_path, head_sha256='a' * 64,
                session_id='session-source',
            )
            learned._apply_spans('赵晴负责签到。', [
                RevisionSpan('person', 0, 2),
                RevisionSpan('trigger', 2, 4),
                RevisionSpan('task', 4, 6),
            ])
            learned.answer('占位')
            learned.observe_source('苏瑶负责签到。', [
                RevisionSpan('person', 0, 2),
                RevisionSpan('trigger', 2, 4),
                RevisionSpan('task', 4, 6),
            ], source_kind='web')
            learned.answer('占位')
            self.assertEqual(learned.answer('赵晴现在负责什么？'), '赵晴签到。')
            self.assertIn('第1条', learned.answer('有哪些待确认记忆？'))

            restored = LearnedRevisionState(
                RevisionState(), None, None, None,
                state_path=state_path, head_sha256='a' * 64,
                session_id='session-restart',
            )
            self.assertEqual(restored.answer('赵晴现在负责什么？'), '赵晴签到。')
            self.assertIn('第1条', restored.answer('有哪些待确认记忆？'))
            restored.observe('确认第1条候选记忆')
            self.assertEqual(restored.answer('占位'), '已确认候选记忆。')
            self.assertEqual(restored.answer('苏瑶现在负责什么？'), '苏瑶签到。')
            self.assertEqual(restored.state.events[-1]['source_kind'], 'user_confirmation')
            self.assertEqual(restored.state.events[-1]['session_id'], 'session-restart')

    def test_tool_receipt_must_match_content_and_source(self):
        key = b'k' * 32
        text = '苏瑶负责签到。'
        receipt = create_receipt(text, source_kind='tool_receipt', key=key)
        self.assertTrue(verify_receipt(
            receipt, text, key=key, expected_source_kind='tool_receipt',
        ))
        self.assertFalse(verify_receipt(
            receipt, text + '篡改', key=key, expected_source_kind='tool_receipt',
        ))

        with TemporaryDirectory() as directory:
            learned = LearnedRevisionState(
                RevisionState(), None, None, None,
                state_path=Path(directory) / 'state.json', head_sha256='a' * 64,
            )
            learned.observe_source(text, [
                RevisionSpan('person', 0, 2),
                RevisionSpan('trigger', 2, 4),
                RevisionSpan('task', 4, 6),
            ], source_kind='tool_receipt', receipt=receipt, receipt_key=key)
            self.assertEqual(learned.state.pending[0]['source_receipt']['receipt_id'], receipt['receipt_id'])
            with self.assertRaises(ValueError):
                learned.observe_source(text, [
                    RevisionSpan('person', 0, 2),
                    RevisionSpan('trigger', 2, 4),
                    RevisionSpan('task', 4, 6),
                ], source_kind='tool_receipt', receipt=receipt, receipt_key=b'x' * 32)

    def test_ed25519_receipt_verifies_signer_and_tampering(self):
        text = '苏瑶负责签到。'
        with TemporaryDirectory() as directory:
            root = Path(directory)
            private_key, public_key = load_or_create_ed25519_keypair(
                root / 'private.pem', root / 'public.pem',
            )
            receipt = create_ed25519_receipt(
                text, source_kind='tool_receipt',
                private_key=private_key, signer_id='tool-a',
            )
            self.assertTrue(verify_receipt(
                receipt, text, public_key=public_key,
                expected_source_kind='tool_receipt',
                expected_signer_id='tool-a',
            ))
            self.assertFalse(verify_receipt(
                receipt, text + '篡改', public_key=public_key,
                expected_source_kind='tool_receipt',
            ))
            self.assertFalse(verify_receipt(
                receipt, text, public_key=public_key,
                expected_source_kind='tool_receipt',
                expected_signer_id='tool-b',
            ))

            learned = LearnedRevisionState(
                RevisionState(), None, None, None,
                state_path=root / 'state.json', head_sha256='a' * 64,
            )
            learned.observe_source(text, [
                RevisionSpan('person', 0, 2),
                RevisionSpan('trigger', 2, 4),
                RevisionSpan('task', 4, 6),
            ], source_kind='tool_receipt', receipt=receipt,
                receipt_public_key=public_key, expected_signer_id='tool-a')
            self.assertEqual(
                learned.state.pending[0]['source_receipt']['format'],
                'spora-source-receipt-v2',
            )


if __name__ == '__main__':
    unittest.main()
