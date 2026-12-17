from copy import deepcopy
import unittest
from unittest.mock import Mock

import torch

from scripts import history_boundary_replay as audit


class ReplayTests(unittest.TestCase):
    def setUp(self):
        site = dict(address='a', bank='b', read='r', residual='d', norm=1.)
        self.trace = dict(prompt='prompt', logits='logits', steps=1, tokens=[1],
                          sites=[site.copy(), site.copy()])
        self.row = dict(deepcopy(self.trace), tokens=[1, 2, 0], question='q', prediction=4, steps=3)
        self.probe = Mock()
        self.probe.prepare.return_value = ({}, [], 4)
        self.probe.capture.return_value = self.trace, (torch.tensor([.25, .625, .125]), [])

    def test_one_step_only(self):
        result = audit.replay(self.probe, 'chat', self.row, 0)
        self.probe.capture.assert_called_once_with('chat', 'q', {}, [], limit=1)
        self.assertEqual(result, dict(probability=.25, rank=2))
        self.assertEqual(audit.replay(self.probe, 'chat', self.row, 1)['rank'], 1)

    def test_step_mismatch(self):
        for change in (dict(prompt='different'), dict(logits='different'), dict(steps=2),
                       dict(tokens=[0]), dict(sites=self.trace['sites'][:1])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit.check_step(self.row, 4, dict(self.trace, **change))
        with self.assertRaises(ValueError):
            audit.check_step(self.row, 7, self.trace)
        for key in self.trace['sites'][1]:
            trace = deepcopy(self.trace)
            trace['sites'][1][key] = None
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.check_step(self.row, 4, trace)

    def test_wrong_greedy_choice(self):
        self.probe.capture.return_value = self.trace, (torch.tensor([.75, .25]), [])
        with self.assertRaisesRegex(ValueError, 'greedy'):
            audit.replay(self.probe, 'chat', self.row, 0)
