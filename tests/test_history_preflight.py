import io
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

from scripts import history_preflight as pre


def sample(commit=4700):
    return dict(physical_free=2048 * pre.MIB, disk_free=2048 * pre.MIB,
                commit_free=commit * pre.MIB, process_commit=11 * pre.MIB,
                process_peak=13 * pre.MIB)


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.log = self.enterContext(patch('sys.stdout', new_callable=io.StringIO))
        self.snapshot = self.enterContext(patch.object(pre, 'snapshot', return_value=sample()))
        self.torch = Mock(__version__='test')
        self.torch.cuda.mem_get_info.return_value = (2050 * pre.MIB, 6144 * pre.MIB)
        self.probe = Mock(STARTUP=2434 * pre.MIB, CAP=1794 * pre.MIB)
        self.load = self.enterContext(patch.object(pre, 'import_module', side_effect=[
            self.torch, Mock(__version__='test'), self.probe]))

    def test_clean_import(self):
        subprocess.run([sys.executable, '-B', '-c',
                        'import sys, scripts.history_preflight; '
                        'assert not set(sys.modules).intersection(("torch", "transformers", '
                        '"scripts.probe_spora_history_intervention"))'], check=True)

    def test_initial_guard(self):
        for key in ('physical_free', 'commit_free', 'disk_free'):
            with self.subTest(key=key):
                self.snapshot.return_value = sample()
                self.snapshot.return_value[key] -= 1
                with self.assertRaisesRegex(RuntimeError, key):
                    pre.run()
                self.load.assert_not_called()

    def test_import_guard(self):
        for count in (1, 2, 3):
            with self.subTest(count=count):
                self.load.reset_mock()
                self.load.side_effect = [self.torch, Mock(__version__='test'), self.probe]
                self.snapshot.side_effect = [sample()] * count + [sample(3457)]
                with self.assertRaisesRegex(RuntimeError, 'commit_free'):
                    pre.run()
                self.assertEqual(self.load.call_count, count)
                self.torch.cuda.mem_get_info.assert_not_called()

    def test_diagnostic_only_at_thresholds(self):
        self.snapshot.side_effect = [sample()] + [sample(3458)] * 4
        pre.run()
        self.probe.main.assert_not_called()
        rows = [json.loads(line) for line in self.log.getvalue().splitlines()]
        self.assertEqual([r['stage'] for r in rows],
                         ['python', 'torch test', 'transformers test', 'probe', 'cuda'])
        self.assertEqual(rows[-1]['mib']['process_peak'], 13)

    def test_cpu_build_stops(self):
        self.torch.version.cuda = None
        with self.assertRaisesRegex(RuntimeError, 'CUDA build'):
            pre.run()
        self.assertEqual(self.load.call_count, 1)

    def test_vram_guard(self):
        self.torch.cuda.mem_get_info.return_value = (2050 * pre.MIB - 1, 6144 * pre.MIB)
        with self.assertRaisesRegex(RuntimeError, 'vram_free'):
            pre.run(Path('unused-reverse.json'))
        self.probe.main.assert_not_called()

    def test_post_cuda_commit_guard(self):
        self.snapshot.side_effect = [sample()] * 4 + [sample(3457)]
        with self.assertRaisesRegex(RuntimeError, 'commit_free'):
            pre.run(Path('unused-reverse.json'))
        self.probe.main.assert_not_called()

    def test_existing_output(self):
        with self.assertRaises(FileExistsError):
            pre.run(Path(__file__))
        self.load.assert_not_called()

    def test_explicit_reverse_only(self):
        pre.run(Path('unused-reverse.json'))
        self.probe.main.assert_called_once_with(['unused-reverse.json', '--reverse'])

    def test_holdout_requires_crossed_output(self):
        for args in ({}, dict(reverse_output=Path('unused.json'))):
            with self.assertRaises(ValueError):
                pre.run(**args, holdout=True)
        with self.assertRaises(FileExistsError):
            pre.run(crossed_output=Path(__file__), holdout=True)
        self.load.assert_not_called()
        pre.run(crossed_output=Path('unused.json'), holdout=True, crossed_reverse=True)
        self.probe.main.assert_called_once_with(['unused.json', '--holdout', '--reverse'])

    def test_crossed_output(self):
        with self.assertRaises(ValueError):
            pre.run(crossed_reverse=True)
        with self.assertRaises(FileExistsError):
            pre.run(crossed_output=Path(__file__))
        self.load.assert_not_called()
        pre.run(crossed_output=Path('cross.json'), crossed_reverse=True)
        self.probe.main.assert_called_once_with(['cross.json', '--crossed', '--reverse'])
