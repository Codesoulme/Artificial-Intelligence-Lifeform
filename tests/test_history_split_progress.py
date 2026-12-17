from array import array
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from scripts import history_split_progress as progress


class ProgressTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / 'trial.json'
        self.partial = Path(str(self.path) + '.partial')
        self.meta = dict(reverse=False, source='v1')
        self.labels = ('a', 'b', 'c')
        self.arms = ('base', 'edit')
        self.modes = ('raw', 'split')
        self.scores = bytes(151936 * 4)
        self.key = sha256(self.scores).hexdigest()
        progress.score_bytes(self.path, self.key, self.scores)

    def pair(self, label, arm):
        return {mode: dict(condition=label + arm, logits=self.key) for mode in self.modes}

    def collect(self, start, resume=False):
        return progress.collect(self.path, self.meta, self.labels, self.arms, self.modes, resume, start)

    def test_preflight_before_model_imports(self):
        checks = progress.sites.history_preflight
        sample = dict(physical_free=4096*checks.MIB, commit_free=checks.IMPORT_MIN*checks.MIB,
                      disk_free=2048*checks.MIB)
        with patch.object(checks, 'snapshot', return_value=sample):
            progress.preflight()
            for name in sample:
                with patch.dict(sample, {name: sample[name]-1}), self.assertRaisesRegex(RuntimeError, name):
                    progress.preflight()

    def test_complete_pairs_survive_an_interruption_within_group(self):
        run = Mock(side_effect=[self.pair('a', 'base'), RuntimeError('resource gate')])
        with self.assertRaises(RuntimeError):
            self.collect(lambda: run)
        self.assertFalse(self.path.exists())
        saved = json.loads(self.partial.read_bytes())
        self.assertEqual(saved['state']['rows'], {'a': {'base': self.pair('a', 'base')}})
        load = Mock()
        for change in [dict(source='other'), dict(reverse=True)]:
            with patch.dict(self.meta, change), self.assertRaises(ValueError):
                self.collect(load, True)
        with self.assertRaises(ValueError):
            self.collect(load)
        load.assert_not_called()
        resumed = Mock(side_effect=self.pair)
        rows = self.collect(lambda: resumed, True)
        plan = [(n, a) for n in self.labels for a in self.arms]
        self.assertEqual([call.args for call in resumed.call_args_list], plan[1:])
        self.assertEqual(rows, {n: {a: self.pair(n, a) for a in self.arms} for n in self.labels})
        self.assertFalse(self.partial.exists())
        with self.assertRaises(ValueError):
            self.collect(load)

    def test_resume_checks_referenced_scores_before_loading_weights(self):
        run = Mock(side_effect=[self.pair('a', 'base'), RuntimeError('interrupted')])
        with self.assertRaises(RuntimeError):
            self.collect(lambda: run)
        before = self.partial.read_bytes()
        path = Path(str(self.path) + '.scores') / (self.key + '.f32')
        path.unlink()
        load = Mock()
        with self.assertRaises(FileNotFoundError):
            self.collect(load, True)
        path.write_bytes(b'x' + self.scores[1:])
        with self.assertRaisesRegex(ValueError, 'Damaged score vector'):
            self.collect(load, True)
        load.assert_not_called()
        self.assertEqual(self.partial.read_bytes(), before)
        path.write_bytes(self.scores)
        with patch.object(progress, 'score_bytes', wraps=progress.score_bytes) as read:
            self.collect(lambda: self.pair, True)
            read.assert_called_once_with(self.path, self.key)

    def test_reverse_final_publication_retry_does_not_load(self):
        self.meta['reverse'] = True
        with patch.object(progress.sites, 'publish_result', side_effect=OSError), self.assertRaises(OSError):
            self.collect(lambda: self.pair)
        load = Mock()
        self.assertEqual(list(self.collect(load, True)), ['c', 'b', 'a'])
        load.assert_not_called()

    def test_bad_group_and_damaged_or_reordered_checkpoint_are_rejected(self):
        with self.assertRaises(ValueError):
            self.collect(lambda: lambda label, arm: {'raw': {}})
        self.assertFalse(self.partial.exists())
        with patch.object(progress.sites, 'publish_result', side_effect=OSError), self.assertRaises(OSError):
            self.collect(lambda: self.pair)
        saved = json.loads(self.partial.read_bytes())
        saved['state']['rows'].pop('a')
        progress.sites.write_atomic(self.partial, saved, replace=True)
        with self.assertRaises(ValueError):
            self.collect(Mock(), True)
        progress.sites.save_progress(self.partial, saved['state'])
        with self.assertRaises(ValueError):
            self.collect(Mock(), True)

    def test_score_digest_size_deduplication_and_damage(self):
        data = bytes(151936 * 4)
        key = sha256(data).hexdigest()
        for _ in range(2):
            self.assertEqual(progress.score_bytes(self.path, key, data), data)
        self.assertEqual(progress.score_bytes(self.path, key), data)
        for bad in ('../other', '0' * 64):
            with self.assertRaises(ValueError):
                progress.score_bytes(self.path, bad, data)
        with self.assertRaises(ValueError):
            progress.score_bytes(self.path, sha256(b'x').hexdigest(), b'x')
        file = Path(str(self.path) + '.scores') / (key + '.f32')
        file.write_bytes(b'x' + data[1:])
        for candidate in (None, data):
            with self.assertRaises(ValueError):
                progress.score_bytes(self.path, key, candidate)

    def test_independent_reduction_catches_wrong_greedy_and_distance(self):
        def trace(values, token, tv):
            scores = array('f', [-1000.]) * 151936
            scores[:2] = array('f', values)
            data = scores.tobytes()
            key = sha256(data).hexdigest()
            progress.score_bytes(self.path, key, data)
            return dict(logits=key, tokens=[token], tv=tv)
        base = trace([0., 0.], 0, 0.)
        changed = trace([0., 1.], 1, math.exp(1)/(1+math.exp(1)) - .5)
        rows = {'group': {'baseline': {'raw': base}, 'peer': {'raw': changed}}}
        progress.verify_scores(self.path, rows)
        for change in [dict(tokens=[0]), dict(tv=.01), dict(tv=float('nan'))]:
            with patch.dict(changed, change), self.assertRaises(ValueError):
                progress.verify_scores(self.path, rows)
