import tempfile
from pathlib import Path
import unittest

from scripts.deepseek_spora_runtime_chat import (
    SporaChat,
    parse_structured_read_command,
    parse_structured_relation_read_command,
    parse_structured_relation_write_command,
    parse_structured_write_command,
    parse_structural_observe_command,
    prepare_structural_profile,
)
from spora.structural_journal import journal_path


class StructuralProfileTests(unittest.TestCase):
    def test_profile_is_copied_once_and_not_overwritten(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            source = root / 'source.pt'
            profile = root / 'profiles/individual.pt'
            source.write_bytes(b'first')
            self.assertEqual(
                prepare_structural_profile(source, profile),
                profile,
            )
            self.assertEqual(profile.read_bytes(), b'first')
            self.assertTrue(journal_path(profile).exists())
            source.write_bytes(b'second')
            prepare_structural_profile(source, profile)
            self.assertEqual(profile.read_bytes(), b'first')

    def test_observe_command_accepts_indices_words_and_sources(self):
        self.assertEqual(
            parse_structural_observe_command('/observe 6 牛奶 direct'),
            (6, 2, 'direct', 1.0),
        )
        self.assertEqual(
            parse_structural_observe_command('/observe 22 水 report'),
            (22, 6, 'report', 1.0),
        )
        self.assertEqual(
            parse_structural_observe_command('/observe 35 7'),
            (35, 7, 'direct', 1.0),
        )
        self.assertIsNone(parse_structural_observe_command('/memory 小林'))

    def test_observe_command_rejects_invalid_fields(self):
        for command in (
            '/observe',
            '/observe key 牛奶',
            '/observe 6 未知饮品',
            '/observe 6 牛奶 arbitrary',
            '/observe -1 牛奶',
        ):
            with self.subTest(command=command):
                with self.assertRaises(ValueError):
                    parse_structural_observe_command(command)

    def test_active_checkpoint_path_prefers_the_loaded_profile(self):
        chat = object.__new__(SporaChat)
        chat.working_checkpoint_path = Path('profile.pt')
        self.assertEqual(chat._active_checkpoint_path(), Path('profile.pt'))

    def test_structured_commands_preserve_identity_fact_and_query(self):
        self.assertEqual(
            parse_structured_write_command(
                '/structured 16 小梅 喜欢喝咖啡 小梅喜欢喝什么'
            ),
            {
                'key': 16,
                'identity_text': '小梅',
                'fact_text': '喜欢喝咖啡',
                'query_text': '小梅喜欢喝什么',
            },
        )
        self.assertEqual(
            parse_structured_read_command('/structured-read 16'),
            16,
        )
        self.assertIsNone(
            parse_structured_write_command('/structured-read 16')
        )
        for command in (
            '/structured',
            '/structured key 小梅 喜欢喝咖啡',
            '/structured-read',
            '/structured-read -1',
        ):
            with self.subTest(command=command):
                with self.assertRaises(ValueError):
                    if command.startswith('/structured-read'):
                        parse_structured_read_command(command)
                    else:
                        parse_structured_write_command(command)

    def test_structured_relation_commands_support_correction(self):
        self.assertEqual(
            parse_structured_relation_write_command(
                '/structured-relation 16 drink_preference 小梅 拿铁 '
                '小梅喜欢喝什么 --replace'
            ),
            {
                'entity': 16,
                'relation': 'drink_preference',
                'identity_text': '小梅',
                'fact_text': '拿铁',
                'query_text': '小梅喜欢喝什么',
                'replace_existing': True,
                'retain_previous': True,
            },
        )
        self.assertEqual(
            parse_structured_relation_read_command(
                '/structured-relation-read 16 drink_preference 1'
            ),
            (16, 'drink_preference', 1),
        )
        with self.assertRaises(ValueError):
            parse_structured_relation_write_command(
                '/structured-relation key drink 小梅 拿铁'
            )


if __name__ == '__main__':
    unittest.main()
