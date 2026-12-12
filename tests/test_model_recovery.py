import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from spora.dna_shadow import DnaShadow
from spora.model_recovery import (
    apply_monitored_parameter_state,
    monitored_parameter_state,
    recover_if_needed,
    state_sha256,
    verify_recovery_bundle,
)
from spora.recovery_bundle_store import activate_bundle, create_bundle


def toy_layer(seed):
    torch.manual_seed(seed)
    layer = torch.nn.Module()
    layer.block = torch.nn.Module()
    layer.block.weight = torch.nn.Parameter(torch.randn(2, 2))
    layer.block.bias = torch.nn.Parameter(torch.randn(2))
    return layer


class ModelRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.layers = {6: toy_layer(1), 12: toy_layer(2)}
        self.allowed = {'block.weight', 'block.bias'}
        self.exact = monitored_parameter_state(self.layers, self.allowed)
        self.blueprint = DnaShadow(self.exact)

    def corrupt_one_bit(self):
        tensor = self.layers[6].block.weight
        bits = tensor.detach().view(torch.int32)
        bits[0, 0] ^= 1

    def test_clean_state_does_not_apply_a_repair(self):
        result = recover_if_needed(self.layers, self.allowed, self.blueprint)
        self.assertEqual(result.status, 'clean')
        self.assertEqual(result.repaired_parameters, 0)

    def test_diagnosed_bit_flip_is_repaired_and_validated(self):
        original = monitored_parameter_state(self.layers, self.allowed)
        self.corrupt_one_bit()
        calls = []
        result = recover_if_needed(
            self.layers,
            self.allowed,
            self.blueprint,
            validate=lambda: calls.append(True) or True,
        )
        self.assertEqual(result.status, 'repaired')
        self.assertEqual(result.repaired_parameters, 1)
        self.assertEqual(calls, [True])
        restored = monitored_parameter_state(self.layers, self.allowed)
        self.assertEqual(state_sha256(restored), state_sha256(original))

    def test_failed_validation_restores_the_pre_repair_state(self):
        self.corrupt_one_bit()
        damaged = state_sha256(monitored_parameter_state(self.layers, self.allowed))
        with self.assertRaisesRegex(ValueError, 'failed validation'):
            recover_if_needed(
                self.layers,
                self.allowed,
                self.blueprint,
                validate=lambda: False,
            )
        after = state_sha256(monitored_parameter_state(self.layers, self.allowed))
        self.assertEqual(after, damaged)

    def test_invalid_state_is_rejected_before_any_parameter_is_written(self):
        before = monitored_parameter_state(self.layers, self.allowed)
        invalid = dict(before)
        invalid['12.block.bias'] = torch.tensor([float('nan'), 0.])
        with self.assertRaisesRegex(ValueError, 'Invalid monitored'):
            apply_monitored_parameter_state(self.layers, self.allowed, invalid)
        after = monitored_parameter_state(self.layers, self.allowed)
        self.assertEqual(state_sha256(after), state_sha256(before))

    def test_active_recovery_bundle_verifies_or_repairs_model_layers(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            blueprint_path = root / 'exact.pt'
            self.blueprint.save(blueprint_path)
            bundle = create_bundle(
                root / 'store',
                'toy-recovery',
                {'exact.pt': blueprint_path},
                metadata={'blueprint_file': 'exact.pt'},
            )
            activate_bundle(
                root / 'store',
                'toy-recovery',
                expected_manifest_sha256=bundle['manifest_sha256'],
            )
            clean = verify_recovery_bundle(root / 'store', self.layers)
            self.assertEqual(clean['recovery']['status'], 'clean')
            self.corrupt_one_bit()
            with self.assertRaisesRegex(ValueError, 'differs from recovery blueprint'):
                verify_recovery_bundle(root / 'store', self.layers)
            repaired = verify_recovery_bundle(root / 'store', self.layers, repair=True)
            self.assertEqual(repaired['recovery']['status'], 'repaired')
            restored = monitored_parameter_state(self.layers, self.allowed)
            self.assertEqual(state_sha256(restored), state_sha256(self.exact))
