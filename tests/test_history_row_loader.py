import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.history_row_loader import (InputRows, PROJECTION_BYTES, SHAPE, STREAM_BYTES,
                                        STREAM_LAYERS, StreamLinear, loader, packed_weights, torch)
from scripts import history_preflight, probe_spora_history_intervention as probe


class RowTests(unittest.TestCase):
    def test_lookup(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'rows.bin'
            weight = torch.arange(30, dtype=torch.bfloat16).view(6, 5)
            path.write_bytes(b'xx' + weight.view(torch.uint8).numpy().tobytes())
            lookup = InputRows(path, 2, weight.shape)
            for indices in (torch.tensor([[5, 2, 2], [0, 5, 3]], dtype=torch.int32),
                            torch.tensor(2), torch.empty(2, 0, dtype=torch.long)):
                self.assertTrue(torch.equal(lookup(indices), weight.half()[indices]))
            for invalid in (-1, 6):
                with self.assertRaises(IndexError):
                    lookup(torch.tensor([invalid]))
            with self.assertRaises(TypeError):
                lookup(torch.tensor([2.5]))
            path.write_bytes(b'short')
            with self.assertRaises(ValueError):
                lookup(torch.tensor([0]))
            with self.assertRaises(ValueError):
                InputRows(path, 2, weight.shape)

    def test_budget(self):
        mib = 1024**2
        self.assertEqual(STREAM_BYTES, 1417.5*mib)
        self.assertFalse(set(STREAM_LAYERS) & {5, 17})
        self.assertEqual(probe.CAP, 1794*mib)
        self.assertEqual(probe.STARTUP, probe.CAP + 640*mib)
        self.assertEqual(history_preflight.LOAD_MIN * mib, probe.STARTUP + 1024**3)
        for required in (0, probe.STARTUP):
            threshold = required + 1024*mib
            probe.check_resources(2048*mib, threshold, 2048*mib, required=required)
            with self.assertRaises(RuntimeError):
                probe.check_resources(2048*mib, threshold - 1, 2048*mib, required=required)

    @unittest.skipUnless((loader.MODEL / 'model.safetensors').exists(), 'Local base required')
    def test_real_rows(self):
        path = loader.MODEL / 'model.safetensors'
        self.assertEqual(loader.sha(path), loader.WEIGHT_SHA)
        with path.open('rb') as f:
            size = int.from_bytes(f.read(8), 'little')
            entry = json.loads(f.read(size))['model.embed_tokens.weight']
            self.assertEqual(entry['shape'], list(SHAPE))
            self.assertEqual(entry['data_offsets'][0], 0)
            lookup = InputRows(path, 8 + size, SHAPE)
            self.check_projections(f, lookup, path, size)
            self.check_packing(f, path, size)
            devices = ['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']
            for device in devices:
                for start in (0, 75899, SHAPE[0]-8):
                    stride = SHAPE[1] * 2
                    block = dict(dtype=entry['dtype'], shape=[8, SHAPE[1]],
                                 data_offsets=[start*stride, (start+8)*stride])
                    ref = loader.stream_fp16_tensor(f, block, 8+size, path.stat().st_size, device)
                    indices = torch.tensor([[7, 0, 7, 2, 3], [5, 4, 6, 1, 0]], device=device)
                    actual = lookup(indices + start)
                    self.assertEqual(actual.dtype, ref.dtype)
                    self.assertTrue(torch.equal(actual, ref[indices]))

    def check_packing(self, f, path, size):
        f.seek(8)
        header = json.loads(f.read(size))
        items = {k: t for k, t in header.items() if k.startswith('model.layers.0.')}
        items['lm_head.weight'] = header['model.norm.weight']
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        weights = packed_weights(f, items, 8+size, path.stat().st_size, device)
        self.assertEqual(set(weights), set(items))
        self.assertEqual(len({w.untyped_storage().data_ptr() for w in weights.values()}), 2)
        for name, item in items.items():
            ref = loader.stream_fp16_tensor(f, item, 8+size, path.stat().st_size, device)
            self.assertTrue(torch.equal(weights[name], ref))

    def check_projections(self, f, lookup, path, size):
        f.seek(8)
        header = json.loads(f.read(size))
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        buffer = bytearray(PROJECTION_BYTES)
        for layer in STREAM_LAYERS:
            for name in ('up_proj', 'gate_proj', 'down_proj'):
                item = header[f'model.layers.{layer}.mlp.{name}.weight']
                proj = StreamLinear(lookup, item, buffer)
                ref = loader.stream_fp16_tensor(f, item, 8+size, path.stat().st_size, device)
                self.assertTrue(torch.equal(proj.materialize(device), ref))
                for count in (1, 12):
                    x = torch.linspace(-1, 1, count*ref.size(1), device=device).half().view(1, count, -1)
                    self.assertTrue(torch.equal(proj(x), torch.nn.functional.linear(x, ref)))
        with self.assertRaises(ValueError):
            StreamLinear(lookup, dict(item, data_offsets=[0, PROJECTION_BYTES]), buffer)
