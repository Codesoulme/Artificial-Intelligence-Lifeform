import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from spora.research_learned_revision_state import LearnedRevisionState
from spora.research_revision_projection import build_projection, load_projection, save_projection
from spora.research_revision_state import RevisionState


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


if __name__ == '__main__':
    unittest.main()
