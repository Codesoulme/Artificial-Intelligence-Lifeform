import json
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

    def group(self, label):
        return {arm: {mode: label for mode in self.modes} for arm in self.arms}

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

    def test_only_complete_groups_survive_an_interruption(self):
        run = Mock(side_effect=[self.group('a'), RuntimeError('resource gate')])
        with self.assertRaises(RuntimeError):
            self.collect(lambda: run)
        self.assertFalse(self.path.exists())
        saved = json.loads(self.partial.read_bytes())
        self.assertEqual(saved['state']['rows'], {'a': self.group('a')})
        load = Mock()
        for change in [dict(source='other'), dict(reverse=True)]:
            with patch.dict(self.meta, change), self.assertRaises(ValueError):
                self.collect(load, True)
        with self.assertRaises(ValueError):
            self.collect(load)
        load.assert_not_called()
        resumed = Mock(side_effect=self.group)
        rows = self.collect(lambda: resumed, True)
        self.assertEqual([call.args[0] for call in resumed.call_args_list], ['b', 'c'])
        self.assertEqual(rows, {name: self.group(name) for name in self.labels})
        self.assertFalse(self.partial.exists())
        with self.assertRaises(ValueError):
            self.collect(load)

    def test_reverse_final_publication_retry_does_not_load(self):
        self.meta['reverse'] = True
        with patch.object(progress.sites, 'publish_result', side_effect=OSError), self.assertRaises(OSError):
            self.collect(lambda: self.group)
        load = Mock()
        self.assertEqual(list(self.collect(load, True)), ['c', 'b', 'a'])
        load.assert_not_called()

    def test_bad_group_and_damaged_or_reordered_checkpoint_are_rejected(self):
        with self.assertRaises(ValueError):
            self.collect(lambda: lambda label: {'base': {}})
        self.assertFalse(self.partial.exists())
        with patch.object(progress.sites, 'publish_result', side_effect=OSError), self.assertRaises(OSError):
            self.collect(lambda: self.group)
        saved = json.loads(self.partial.read_bytes())
        saved['state']['rows'].pop('a')
        progress.sites.write_atomic(self.partial, saved, replace=True)
        with self.assertRaises(ValueError):
            self.collect(Mock(), True)
        progress.sites.save_progress(self.partial, saved['state'])
        with self.assertRaises(ValueError):
            self.collect(Mock(), True)
