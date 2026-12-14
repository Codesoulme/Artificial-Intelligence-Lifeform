import json
from pathlib import Path
import tempfile
import unittest

from scripts.generate_spora_provenance_evidence_sft import build


class ProvenanceEvidenceSFTTests(unittest.TestCase):
    def test_evidence_is_attached_without_rewriting_answer(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'source.json'
            path.write_text(json.dumps({
                'examples': [{
                    'category': 'origin',
                    'messages': [
                        {'role': 'user', 'content': '你的底座权重从哪里来？'},
                        {'role': 'assistant', 'content': '项目回答。'},
                    ],
                }],
            }, ensure_ascii=False), encoding='utf-8')
            payload, skipped = build(path, 'dev')
        self.assertEqual(skipped, 0)
        example = payload['examples'][0]
        self.assertIn('不是角色设定或行为规则', example['messages'][0]['content'])
        self.assertIn('用户问题：你的底座权重从哪里来？', example['messages'][0]['content'])
        self.assertEqual(example['messages'][1]['content'], '项目回答。')
        self.assertEqual(example['evidence_fact_ids'], ['base_model'])


if __name__ == '__main__':
    unittest.main()
