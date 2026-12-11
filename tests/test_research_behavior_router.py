from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from spora.research_behavior_router import (
    BehaviorRouter, BehaviorRouterModel, save_behavior_router,
)


class CharacterTokenizer:
    def __init__(self, characters):
        self.vocab = {character: index for index, character in enumerate(characters)}

    def encode(self, text, add_special_tokens=False):
        return [self.vocab[character] for character in text]


class BehaviorRouterTests(unittest.TestCase):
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
