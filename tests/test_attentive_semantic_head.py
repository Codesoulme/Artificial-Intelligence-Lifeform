import unittest

import torch
from torch import nn
from scripts.deepseek_spora_attentive_sequence_pilot import gate_supervision_loss
from spora.research_attentive_semantic_head import AttentiveSemanticHead, use_attentive_slots


class AttentiveSemanticHeadTests(unittest.TestCase):
    def test_inactive_and_masked_slots(self):
        torch.manual_seed(5)
        base = nn.Linear(4, 6, bias=False)
        head = AttentiveSemanticHead(base, rank=2, max_slots=2)
        hidden = torch.randn(2, 3, 4)
        slots = torch.randn(2, 2, 4)
        mask = torch.tensor([[True, False], [True, False]])
        torch.testing.assert_close(head(hidden), base(hidden))
        changed = slots.clone()
        changed[:, 1] += 100
        torch.testing.assert_close(head.read(hidden, slots, mask), head.read(hidden, changed, mask))
        with use_attentive_slots(slots, mask):
            self.assertFalse(torch.equal(head(hidden), base(hidden)))
        torch.testing.assert_close(head(hidden), base(hidden))

    def test_causal_in_hidden_positions_and_gradients(self):
        torch.manual_seed(6)
        head = AttentiveSemanticHead(nn.Linear(4, 6, bias=False), rank=2, max_slots=2)
        hidden = torch.randn(1, 3, 4)
        changed = hidden.clone()
        changed[:, 2] += 20
        slots = torch.randn(1, 2, 4)
        mask = torch.ones(1, 2, dtype=torch.bool)
        first = head.adjusted_sequence(hidden, slots, mask)
        second = head.adjusted_sequence(changed, slots, mask)
        torch.testing.assert_close(first[:, :2], second[:, :2])
        first.square().sum().backward()
        self.assertIsNotNone(head.query.weight.grad)
        self.assertIsNotNone(head.key.weight.grad)
        self.assertIsNone(head.base.weight.grad)

    def test_rejects_empty_mask_and_nested_context(self):
        slots = torch.randn(1, 2, 4)
        with self.assertRaisesRegex(ValueError, 'nonempty'):
            with use_attentive_slots(slots, torch.zeros(1, 2, dtype=torch.bool)):
                pass
        with use_attentive_slots(slots):
            with self.assertRaisesRegex(ValueError, 'Nested'):
                with use_attentive_slots(slots):
                    pass

    def test_count_aware_gate_distinguishes_single_and_two_slots(self):
        head = AttentiveSemanticHead(nn.Linear(4, 6, bias=False), rank=2, max_slots=2, count_aware=True)
        with torch.no_grad():
            head.count_gate.weight.copy_(torch.tensor([[1.], [-1.]]))
        hidden = torch.randn(1, 1, 4)
        single = head.control_logits(hidden, torch.tensor([[True, False]]))
        pair = head.control_logits(hidden, torch.tensor([[True, True]]))
        torch.testing.assert_close(pair - single, torch.tensor([[[1., -1.]]]))

    def test_writer_gradient_requires_explicit_opt_in_and_masks_padding(self):
        torch.manual_seed(12)
        for count_aware in (False, True):
            head = AttentiveSemanticHead(nn.Linear(4, 6, bias=False), rank=2, max_slots=2,
                                         count_aware=count_aware)
            hidden = torch.randn(1, 2, 4)
            slots = torch.randn(1, 2, 4, requires_grad=True)
            mask = torch.tensor([[True, False]])
            head.adjusted_sequence(hidden, slots, mask).sum().backward()
            self.assertIsNone(slots.grad)
            head.zero_grad(set_to_none=True)
            head.adjusted_sequence(hidden, slots, mask, detach_slots=False).square().sum().backward()
            self.assertGreater(slots.grad[:, 0].abs().sum().item(), 0)
            self.assertEqual(slots.grad[:, 1].abs().sum().item(), 0)

    def test_gate_supervision_excludes_padding(self):
        labels = torch.tensor([[7, 99, -100]])
        good = torch.tensor([[[8., -8.], [-8., 8.], [-100., 100.]]])
        bad = -good
        self.assertLess(gate_supervision_loss(good, labels, 99).item(), 0.01)
        self.assertGreater(gate_supervision_loss(bad, labels, 99).item(), 5.)


if __name__ == '__main__':
    unittest.main()
