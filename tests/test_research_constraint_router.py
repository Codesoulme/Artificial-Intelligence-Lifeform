import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from spora.research_constraint_router import (
    ConstraintExpertRouter,
    ConstraintRouterModel,
    save_constraint_router,
)


class CharacterTokenizer:
    def __init__(self, characters):
        self.vocab = {character: index for index, character in enumerate(characters)}

    def encode(self, text, add_special_tokens=False):
        return [self.vocab[character] for character in text]


class ConstraintRouterTests(unittest.TestCase):
    def test_router_persists_constraint_decision(self):
        characters = '状态普通'
        tokenizer = CharacterTokenizer(characters)
        embedding = torch.eye(4)
        model = ConstraintRouterModel(4)
        with torch.no_grad():
            model.projection.weight.copy_(torch.tensor([
                [0., 0., 0., 0.],
                [10., 0., 0., 0.],
            ]))
            model.projection.bias.zero_()
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'router.pt'
            save_constraint_router(
                path,
                model,
                threshold=.5,
                margin=.2,
                embedding_sha256='a' * 64,
                feature_bins=0,
            )
            router = ConstraintExpertRouter.load(path)
            self.assertEqual(router.route(embedding, tokenizer, '状'), 'constraint_state')
            self.assertIsNone(router.route(embedding, tokenizer, '普'))


if __name__ == '__main__':
    unittest.main()
