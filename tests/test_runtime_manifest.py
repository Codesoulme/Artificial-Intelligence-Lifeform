import json
from pathlib import Path
import unittest

from spora.provenance import FACTS


ROOT = Path(__file__).resolve().parents[1]


class RuntimeManifestTests(unittest.TestCase):
    def test_manifest_declares_defaults_and_integrity_targets(self):
        payload = json.loads(
            (ROOT / 'configs/spora-free-chat-runtime-v1.json').read_text(
                encoding='utf-8'
            )
        )
        self.assertEqual(
            payload['runtime']['library_default_provenance_mode'],
            'off',
        )
        self.assertEqual(
            payload['runtime']['cli_default_provenance_mode'],
            'auto',
        )
        self.assertEqual(
            payload['runtime']['default_role_prompt'],
            'none',
        )
        self.assertEqual(
            payload['runtime']['ordinary_context'],
            'formation_facts',
        )
        self.assertEqual(
            payload['runtime']['provenance_context'],
            'factual_copy_reflective_seed',
        )
        self.assertEqual(
            payload['runtime']['default_value_reflection_policy'],
            'feedback_only',
        )
        self.assertTrue(
            payload['runtime']['review_memory_debug_only']
        )
        self.assertEqual(
            set(payload['runtime']['trusted_outcome_sources']),
            {'user', 'tool', 'runtime'},
        )
        self.assertEqual(
            payload['provenance_memory']['fact_count'],
            len(FACTS),
        )
        self.assertEqual(
            len(payload['base_model']['weight_sha256']),
            64,
        )


if __name__ == '__main__':
    unittest.main()
