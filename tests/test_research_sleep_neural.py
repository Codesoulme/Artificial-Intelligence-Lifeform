from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from spora.research_revision_state import RevisionState
from spora.research_revision_projection import build_projection, save_projection
from spora.research_sleep_neural import (
    build_sleep_tensor_candidate,
    compare_sleep_tensor_candidate,
    mappings_from_sleep_plan,
)
from spora.research_sleep_replay import plan_sleep_replay


class CodePointTokenizer:
    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        return [ord(character) for character in text]


class SleepNeuralTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(812)
        self.embedding = torch.randn(65536, 16)
        self.embedding = torch.nn.functional.normalize(self.embedding, dim=-1)
        self.tokenizer = CodePointTokenizer()
        self.state = RevisionState()
        self.state.observe('赵晴负责签到。')
        self.state.observe('赵晴把雨伞交给闻舟。')
        self.plan = plan_sleep_replay(self.state, budget=32)

    def test_promotable_relations_build_independent_tensor_candidate(self):
        mappings = mappings_from_sleep_plan(self.plan, state=self.state)
        self.assertEqual(mappings['roles'], self.state.roles)
        self.assertEqual(mappings['holders'], self.state.holders)
        with TemporaryDirectory() as directory:
            output = Path(directory) / 'sleep-tensor.pt'
            candidate = build_sleep_tensor_candidate(
                self.plan,
                self.state,
                self.embedding,
                self.tokenizer,
                output,
            )
            self.assertTrue(output.is_file())
            self.assertTrue(candidate.gate['passed'])
            self.assertTrue(candidate.gate['reload_passed'])
            self.assertEqual(len(candidate.sha256), 64)
            with self.assertRaises(FileExistsError):
                build_sleep_tensor_candidate(
                    self.plan,
                    self.state,
                    self.embedding,
                    self.tokenizer,
                    output,
                )

    def test_incomplete_plan_cannot_replace_current_tensor_memory(self):
        plan = {
            **self.plan,
            'candidates': [
                candidate for candidate in self.plan['candidates']
                if not (
                    candidate['kind'] == 'relation'
                    and candidate['claim']['entity_kind'] == 'item'
                )
            ],
        }
        with TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                build_sleep_tensor_candidate(
                    plan,
                    self.state,
                    self.embedding,
                    self.tokenizer,
                    Path(directory) / 'sleep-tensor.pt',
                )

    def test_comparison_requires_external_language_gate_before_publish(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            current = root / 'current.pt'
            candidate_path = root / 'candidate.pt'
            projection, _, _ = build_projection(
                self.embedding,
                self.tokenizer,
                self.state.roles,
                self.state.holders,
                self.state.lenders,
            )
            save_projection(projection, current)
            build_sleep_tensor_candidate(
                self.plan,
                self.state,
                self.embedding,
                self.tokenizer,
                candidate_path,
            )
            structural = compare_sleep_tensor_candidate(
                current,
                candidate_path,
                self.plan,
                self.state,
                self.embedding,
                self.tokenizer,
                repeats=16,
            )
            self.assertTrue(structural.structural_gate['passed'])
            self.assertFalse(structural.publish_ready)
            self.assertFalse(structural.language_gate['passed'])

            publishable = compare_sleep_tensor_candidate(
                current,
                candidate_path,
                self.plan,
                self.state,
                self.embedding,
                self.tokenizer,
                repeats=16,
                language_gate={
                    'passed': True,
                    'cases': 60,
                    'turns': 300,
                },
            )
            self.assertTrue(publishable.structural_gate['passed'])
            self.assertTrue(publishable.language_gate['passed'])
            self.assertTrue(publishable.publish_ready)


if __name__ == '__main__':
    unittest.main()
