import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import score_spora_receipt_sources as scores


class ReceiptScoreTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(status='observed', ended=True, body=True, length=4) for _ in range(16)]

    def test_correct_answer_and_support_are_separate(self):
        result = scores.grade(self.rows, ['11']*3+['10', '01']+['00']*11)
        self.assertEqual(result['correct'], [0, 1, 2, 3])
        self.assertEqual(result['grounded'], [0, 1, 2, 4])
        self.assertEqual(result['strict'], [0, 1, 2])
        self.assertEqual(result['complete'], {'3': [0], '4': []})
        self.assertEqual(result['groups'], dict(missing=[0], counted=[1, 2], lookup=[]))

    def test_missing_outputs_cannot_count_as_correct(self):
        self.rows[0]['ended'] = False
        self.rows[1]['status'] = 'ambiguous'
        self.rows[2]['body'] = False
        result = scores.grade(self.rows, ['--']*3+['11']*13)
        self.assertEqual(result['truncated'], [0])
        self.assertEqual(result['unavailable'], [1, 2])
        for labels in (['--']*16, ['11']*16, ['--']*3+['11']*12, ['--']*3+['12']*13):
            with self.assertRaises(ValueError):
                scores.grade(self.rows, labels)

    def test_comparisons_use_the_correct_control_and_bind_results(self):
        def save(name, obj):
            data = json.dumps(obj).encode()
            (root/name).write_bytes(data)
            return scores.hashlib.sha256(data).hexdigest()

        with TemporaryDirectory() as folder:
            root = Path(folder)
            obj = dict(protocol=dict(plan='pin'), files={}, summary={})
            labels = {}
            for i, arm in enumerate(scores.ARMS):
                labels[arm] = ['00']*16
                labels[arm][i] = '11'
                for offset in (0, 8):
                    key = f'{arm}-{offset}'
                    obj['files'][key] = save(key+'.json', dict(sequences=[[1, 2, 3, 4]]*8))
                    obj['summary'][key] = self.rows[offset:offset+8]
            review = dict(source='synthetic_project_review', labels=labels, plan='pin', result=save('result.json', obj))
            result = scores.summarize(root, review)
            self.assertEqual(result['label']['comparison']['lost'], [0])
            self.assertEqual(result['select']['comparison']['lost'], [1])
            self.assertEqual(result['hypothesis']['comparison']['gained'], [3])
            with self.assertRaisesRegex(ValueError, 'another input'):
                scores.summarize(root, dict(review, plan='other'))
            save('raw-8.json', {})
            with self.assertRaisesRegex(ValueError, 'Changed'):
                scores.summarize(root, review)
