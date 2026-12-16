from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import audit_spora_ui_pending_intent as trial


class PendingAnswerTests(unittest.TestCase):
    def test_shape_is_not_a_semantic_pass(self):
        spec = trial.presentation.ui_spec(['14:00', trial.OPTIONS[-1]])
        raw = trial.presentation.serialize(spec)
        self.assertEqual(trial.inspect(raw, '14:00'), dict(valid=True, text=False, bound=True))
        self.assertFalse(trial.inspect(raw, '09:00')['bound'])
        self.assertFalse(trial.inspect(raw + raw, '14:00')['bound'])
        spec.root.children[0].actions[0].payload['intent'] = '09:00'
        self.assertFalse(trial.inspect(trial.presentation.serialize(spec), '14:00')['bound'])

    def test_control_pairs_change_only_one_observation(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)/'source'
            trial.collect(root)
            rows = [trial.project(root/f'{i}.json', case) for i, case in enumerate(trial.CASES)]
            for left, right in zip(rows[::2], rows[1::2], strict=True):
                self.assertEqual(left['status'], right['status'])
                self.assertEqual(left['question'].replace('再改选09:00', '再改选14:00'), right['question'])
            for first, other in zip(rows[:2], rows[-2:], strict=True):
                self.assertEqual(first['desired'], other['desired'])
                self.assertEqual(first['question'].replace('先改选11:00', '先改选16:00'), other['question'])
            with self.assertRaisesRegex(ValueError, 'history'):
                trial.project(root/'0.json', trial.CASES[1])
