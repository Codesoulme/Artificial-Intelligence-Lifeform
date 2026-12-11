from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from spora.research_behavior_router import (
    BehaviorRouter, BehaviorRouterModel, route_outputs, routing_metrics,
    save_behavior_router, select_routing_thresholds,
)


class CharacterTokenizer:
    def __init__(self, characters):
        self.vocab = {character: index for index, character in enumerate(characters)}

    def encode(self, text, add_special_tokens=False):
        return [self.vocab[character] for character in text]


class BehaviorRouterTests(unittest.TestCase):
    def test_router_persists_exemplar_probabilities(self):
        characters = '你点条天'
        tokenizer = CharacterTokenizer(characters)
        embedding = torch.eye(4)
        model = BehaviorRouterModel(4)
        with torch.no_grad():
            model.projection.weight.zero_()
            model.projection.bias.zero_()
        exemplar_features = torch.eye(4)
        exemplar_labels = torch.tensor([1, 2, 3, 4])
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'router.pt'
            save_behavior_router(
                path,
                model,
                threshold=.5,
                margin=.2,
                embedding_sha256='a' * 64,
                exemplar_features=exemplar_features,
                exemplar_labels=exemplar_labels,
                exemplar_weight=1.,
                exemplar_k=1,
                feature_bins=0,
            )
            restored = BehaviorRouter.load(path)
            self.assertEqual(restored.route(embedding, tokenizer, '你'), 'identity')
            self.assertEqual(restored.route(embedding, tokenizer, '点'), 'time_surface')

    def test_routing_metrics_and_calibration_respect_false_activation_budget(self):
        probabilities = torch.tensor([
            [.05, .80, .10, .03, .02],
            [.80, .05, .05, .05, .05],
            [.05, .05, .85, .02, .03],
            [.30, .25, .20, .15, .10],
            [.05, .90, .02, .02, .01],
        ])
        expected = ['identity', 'general', 'time_surface', 'general', 'general']
        outputs = route_outputs(probabilities, threshold=.7, margin=.4)
        self.assertEqual(
            outputs,
            ['identity', None, 'time_surface', None, 'identity'],
        )
        metrics = routing_metrics(outputs, expected)
        self.assertEqual(metrics['passed'], 4)
        self.assertEqual(metrics['false_activations'], 1)
        thresholds, margins, calibrated = select_routing_thresholds(
            probabilities,
            expected,
            max_false_activation=0.,
        )
        self.assertLessEqual(calibrated['false_activations'], 0)
        self.assertEqual(len(thresholds), 5)
        self.assertEqual(len(margins), 5)
        self.assertGreaterEqual(min(thresholds[1:]), .35)
        self.assertGreaterEqual(min(margins), 0.)

    def test_router_persists_and_routes_embedding_features(self):
        characters = '你点条天'
        tokenizer = CharacterTokenizer(characters)
        embedding = torch.eye(4)
        model = BehaviorRouterModel(4)
        with torch.no_grad():
            model.projection.weight.copy_(torch.tensor([
                [0., 0., 0., 10.],
                [10., 0., 0., 0.],
                [0., 10., 0., 0.],
                [0., 0., 10., 0.],
                [0., 0., 0., 0.],
            ]))
            model.projection.bias.zero_()
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'router.pt'
            save_behavior_router(
                path, model, threshold=.5, margin=.2,
                embedding_sha256='a' * 64, feature_bins=0,
            )
            restored = BehaviorRouter.load(path)
            self.assertEqual(restored.route(embedding, tokenizer, '你'), 'identity')
            self.assertEqual(restored.route(embedding, tokenizer, '点'), 'time_surface')
            self.assertEqual(restored.route(embedding, tokenizer, '条'), 'numbered_list')
            self.assertIsNone(restored.route(embedding, tokenizer, '天'))


if __name__ == '__main__':
    unittest.main()
