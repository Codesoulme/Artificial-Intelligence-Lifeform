from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import train_spora_receipt_pairs as training
from scripts import score_spora_receipt_pairs as scoring

torch, pairs = training.torch, training.trial.pairs


class ReceiptPairs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.folder = Path(temp.name)/'source'
        pairs.collect(cls.folder)
        cls.groups, cls.sources = pairs.dataset(cls.folder)

    def test_balanced_disjoint_pairs(self):
        self.assertEqual(len(self.sources), 24)
        for name in ('train0', 'train1', 'train2', 'train3', 'test0', 'test1'):
            rows = self.groups[name]
            for i in (0, 1):
                self.assertEqual(sum(bool(r['outcome']) for r in rows[i::2]), 2)
                self.assertEqual(sorted(r['positive'] for r in rows[i::2]),
                                 sorted(r['negative'] for r in rows[i::2]))
        self.assertEqual(len({r['question'] for g in self.groups.values() for r in g}), 64)

    def test_bad_labels_and_misbound_receipts(self):
        for key in ('source', 'question', 'positive', 'negative', 'support', 'action', 'outcome', 'target'):
            rows = deepcopy(self.groups['train0'])
            rows[0][key] = rows[5][key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                pairs.check_grid(rows, 0, pairs.TRAIN[0])

    def test_split_overlap(self):
        with patch.object(pairs, 'TEST', pairs.TRAIN[:2]), self.assertRaises(ValueError):
            pairs.validate_split()

    def test_strict_pairs_and_unique_support(self):
        labels = {k: [pairs.flow.clock(row['positive'])+'+' for row in self.groups[k]]
                  for k in ('test0', 'test1', 'support')}
        meta = {k: [dict(ended=True, status='observed', body=True) for _ in v] for k, v in labels.items()}
        full = scoring.grade(self.groups, meta, labels)
        self.assertEqual((full['strict'], full['own'], full['unrelated']), (16, 8, 8))
        short = scoring.grade(self.groups, meta, labels, support=True)
        self.assertEqual((short['strict'], short['own']), (8, 4))
        labels['test0'][0] = '09:20-'
        labels['test1'][0] = '11:40-'
        changed = scoring.grade(self.groups, meta, labels)
        self.assertEqual((changed['false_update'], changed['strict'], changed['correct']), (1, 14, 15))
        self.assertEqual((changed['own'], changed['unrelated']), (6, 6))
        meta['test1'][1]['ended'] = False
        with self.assertRaises(ValueError):
            scoring.grade(self.groups, meta, labels)
        labels['test1'][1] = '-'
        self.assertEqual(scoring.grade(self.groups, meta, labels)['truncated'], 1)

    def test_objective_and_bad_gradients(self):
        x = torch.tensor([3., -2.], requires_grad=True)
        parent = x.detach()
        loss = training.objective(x, parent)
        training.backward({'x': x}, loss)
        self.assertLess(x.grad[0], 0)
        self.assertGreater(x.grad[1], 0)
        self.assertLess(training.objective(x-x.grad, parent), loss)
        with self.assertRaises(ValueError):
            training.backward({'x': x}, x.sum()*float('nan'))

    def test_shifted_score_matches_autoregressive_sum(self):
        table = torch.arange(25).view(5, 5).float().sin()

        class Tiny:
            device = 'cpu'

            def __call__(self, input_ids, use_cache, logits_to_keep):
                return SimpleNamespace(logits=table[input_ids[:, -logits_to_keep:]])

        result = training.scores(Tiny(), ([0, 2], [[1, 3], [4, 0]]))
        lp = table.log_softmax(-1)
        torch.testing.assert_close(result, torch.stack([lp[2, 1]+lp[1, 3], lp[2, 4]+lp[4, 0]]))

    def test_unload_on_exception_and_strict_restore(self):
        model = torch.nn.Module()
        model.model = torch.nn.Module()
        model.model.layers = torch.nn.ModuleList([torch.nn.Module() for _ in range(24)])
        attn = model.model.layers[23].self_attn = torch.nn.Module()
        attn.q_proj = torch.nn.Linear(8, 8)
        attn.v_proj = torch.nn.Linear(8, 4)
        model.requires_grad_(False)
        base = attn.q_proj
        x = torch.randn(3, 8)
        with TemporaryDirectory() as tmp, self.assertRaisesRegex(RuntimeError, 'stop'):
            path = Path(tmp)/'test.pt'
            with training.attach(model) as params:
                self.assertTrue(torch.equal(base(x), attn.q_proj(x)))
                self.assertEqual(len(params), 4)
                torch.save({k: v.detach() for k, v in params.items()}, path)
                pin = pairs.audit.sha(path)
                with self.assertRaises(ValueError):
                    training.restore(params, path, '0'*64)
                training.restore(params, path, pin)
                with torch.no_grad():
                    params['q_proj.up'].fill_(1.)
                self.assertFalse(torch.equal(base(x), attn.q_proj(x)))
                raise RuntimeError('stop')
        self.assertIs(base, attn.q_proj)
        self.assertFalse(any(p.requires_grad for p in model.parameters()))
