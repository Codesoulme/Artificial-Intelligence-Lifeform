import unittest

import torch

from scripts import history_reader_audit as audit
from spora.integrated_open_base import NativeSPORAMemoryReader, ScaledOpenBaseMemory


class ReaderAuditTests(unittest.TestCase):
    def test_transfer_checks_both_sites_without_assuming_query_copy(self):
        legacy = ScaledOpenBaseMemory(16, 8, 0.5)
        native = NativeSPORAMemoryReader(16, 8, 0.5)
        native.initialize_from_legacy(legacy)
        source = legacy.state_dict()
        del source['query.0.weight'], source['query.1.weight']
        state = native.state_dict()
        audit.verify_transfer(state, source)
        for i in range(2):
            for field in ('read_out.weight', 'read_out.bias', 'read_gate.weight', 'read_gate.bias'):
                key = f'native_sites.{i}.{field}'
                with self.subTest(key=key), self.assertRaises(ValueError):
                    audit.verify_transfer({**state, key: state[key] + 1}, source)

    def test_compare_by_name_shape_dtype_and_value(self):
        a, b = torch.ones(2), torch.zeros(2)
        expected = dict(a=a, b=b)
        audit.compare(dict(b=b.clone(), a=a.clone()), expected)
        for actual in (dict(a=a), dict(a=b, b=a), dict(a=a.double(), b=b),
                       dict(a=a.reshape(1, 2), b=b), dict(a=a, b=b, c=b)):
            with self.assertRaises(ValueError):
                audit.compare(actual, expected)

    def test_integrity_covers_non_reader_state_and_binding(self):
        meta = dict(base_sha256=audit.BASE, reader=audit.CONFIG)
        tensors = {'reader/a': torch.ones(1), 'other': torch.zeros(1)}
        payload = dict(metadata=meta, tensors=tensors, integrity_sha256=audit._digest(meta, tensors))
        self.assertEqual(set(audit.reader_state(payload)), {'a'})
        tensors['other'].add_(1)
        with self.assertRaisesRegex(ValueError, 'integrity'):
            audit.reader_state(payload)
        for change in (dict(base_sha256='other'), dict(reader=dict(audit.CONFIG, layers=[5, 16]))):
            changed = dict(meta, **change)
            with self.assertRaisesRegex(ValueError, 'configuration'):
                audit.reader_state(dict(payload, metadata=changed,
                                        integrity_sha256=audit._digest(changed, tensors)))
