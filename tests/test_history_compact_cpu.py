from copy import deepcopy
from hashlib import sha256
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts import history_compact_cpu as compact


class CompactTests(unittest.TestCase):
    def test_layout_and_system_reserves(self):
        self.assertEqual(set(compact.LAYERS), set(range(28)) - {5, 17})
        self.assertEqual(len(compact.LAYERS), 26)
        for extra in (1664, 1280, 1216, 192, 128, 0):
            sample = {k: n * compact.checks.MIB for k, n in
                      dict(physical_free=2048 + extra, commit_free=1024 + extra, disk_free=2048).items()}
            with patch.object(compact.checks, 'snapshot', return_value=sample), patch('builtins.print'):
                compact.check('test', extra)
                for name in sample:
                    with patch.dict(sample, {name: sample[name] - 1}), self.assertRaisesRegex(RuntimeError, name):
                        compact.check('test', extra)

    def test_reference_checks_both_readers_and_restores_after_drift(self):
        site = dict(bank='b', address='a', read='r', residual='h', norm=1.)
        row = dict(prediction=2, steps=1, logits='v', prompt='p', tokens=[6], sites=[site, site])
        off = dict(row, logits='w')
        data = json.dumps(dict(rows=dict(off=[off], both=[row]))).encode()
        probe = Mock()
        probe.ROOT = unittest.mock.MagicMock()
        probe.ROOT.__truediv__.return_value.read_bytes.return_value = data
        probe.crossed_cases.return_value = [dict(question='q')]
        probe.prepare.return_value = ({}, [], 2)
        original = Mock()
        reader = SimpleNamespace(forward=original)
        chat = SimpleNamespace(decoder=SimpleNamespace(layer_indices=(5, 17), reader=reader))
        with self.assertRaisesRegex(ValueError, 'reference'):
            compact.verify_control(probe, chat)
        probe.prepare.assert_not_called()
        with patch.object(compact, 'REFERENCE', sha256(data).hexdigest()):
            probe.capture.side_effect = [(off, None), (row, None)]
            compact.verify_control(probe, chat)
            self.assertIs(reader.forward, original)
            bad = deepcopy(row)
            bad['sites'][1]['residual'] = 'changed'
            for pair in ((row, row), (off, bad)):
                probe.capture.side_effect = [(trace, None) for trace in pair]
                with self.assertRaises(ValueError):
                    compact.verify_control(probe, chat)
                self.assertIs(reader.forward, original)
