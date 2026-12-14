from unittest.mock import patch
import unittest

from scripts import run_spora_receipt_streamed as runner

torch = runner.torch


class StreamedReceiptTests(unittest.TestCase):
    def test_table_keeps_all_rows_dtype_and_output_order(self):
        data = torch.arange(42, dtype=torch.float16).reshape(7, 6)
        table = torch.nn.Embedding.from_pretrained(data, freeze=True, padding_idx=0)
        lookup = runner.HostLookup(table)
        self.assertEqual(list(lookup.parameters()), [])
        self.assertEqual(lookup.weight.data_ptr(), table.weight.data_ptr())
        for ids in (torch.tensor([[0, 0, 6, 3], [2, 5, 2, 4]]), torch.arange(7).reshape(7, 1)):
            out = lookup(ids)
            self.assertTrue(torch.equal(out, table(ids)))
            self.assertEqual(out.dtype, torch.float16)
            self.assertEqual(out.device, ids.device)
        with self.assertRaises(IndexError):
            lookup(torch.tensor([7]))

    def test_trainable_or_renormalizing_lookups_are_not_supported(self):
        with self.assertRaisesRegex(ValueError, 'immutable'):
            runner.HostLookup(torch.nn.Embedding(4, 2))
        with self.assertRaisesRegex(ValueError, 'immutable'):
            runner.HostLookup(torch.nn.Embedding(4, 2, max_norm=1.).requires_grad_(False))

    def test_low_memory_does_not_start_weight_loading(self):
        with patch.object(runner.audit, 'configure_cuda_reduction_precision'), \
                patch.object(torch.cuda, 'mem_get_info', return_value=(runner.CAP, 6144*runner.MIB)), \
                patch.object(runner.loader, 'load_full_streamed') as load:
            with self.assertRaises(MemoryError):
                runner.load_model()
            load.assert_not_called()

    def test_manifest_binds_plan_loader_and_reference(self):
        protocol = runner.manifest('frozen-plan')
        self.assertEqual(protocol['reference'], runner.study.worlds.V1_RESULT)
        self.assertNotEqual(protocol, runner.manifest('other-plan'))
        with patch.object(runner.audit, 'sha', return_value='different'):
            self.assertNotEqual(protocol, runner.manifest('frozen-plan'))

    def test_resume_requires_a_contiguous_prefix_and_identical_protocol(self):
        protocol = runner.manifest('plan')
        batches = ['reference', 'raw-0', 'raw-8', 'label-0']
        files = {'raw-0': 'second', 'reference': 'first'}
        point = dict(protocol=protocol, files=files)
        self.assertEqual(runner.prefix(point, protocol, batches), files)
        for wrong in ({}, {'raw-0': 'b'}, {'reference': 'a', 'raw-8': 'b'}, {'other': 'x'}):
            with self.assertRaisesRegex(ValueError, 'prefix'):
                runner.prefix(dict(point, files=wrong), protocol, batches)
        with self.assertRaisesRegex(ValueError, 'prefix'):
            runner.prefix(point, dict(protocol, plan='other'), batches)

    def test_allocator_maintenance_does_not_change_forward_and_is_removed(self):
        model = torch.nn.Identity()
        value = torch.ones(1)

        def interrupted(model, *_):
            for _ in range(129):
                self.assertIs(model(value), value)
            raise RuntimeError('stop')

        with patch.object(torch.cuda, 'empty_cache') as release, \
                patch.object(runner.study, 'generate', side_effect=interrupted):
            with self.assertRaisesRegex(RuntimeError, 'stop'):
                runner.decode(model, None, None)
        self.assertEqual(release.call_count, 3)
        self.assertFalse(model._forward_pre_hooks)

    def test_only_pinned_v2_checkpoint_can_cross_the_cap_change(self):
        protocol = runner.manifest('frozen')
        old = dict(protocol, script=runner.V2_SCRIPT, cap=3300*runner.MIB)
        batches = ['reference', 'raw-0', 'raw-8']
        files = dict(reference='a', **{'raw-0': 'b'})
        saved = dict(protocol=old, files=files)
        self.assertEqual(runner.prefix(saved, protocol, batches, runner.V2_CHECKPOINT), files)
        with self.assertRaisesRegex(ValueError, 'prefix'):
            runner.prefix(saved, protocol, batches, 'unrecognized')
        with self.assertRaisesRegex(ValueError, 'prefix'):
            runner.prefix(saved, dict(protocol, loader='changed'), batches, runner.V2_CHECKPOINT)
