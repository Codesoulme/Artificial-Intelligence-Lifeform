import json
import unittest
from unittest.mock import patch

import torch

from scripts import train_spora_ui_mode_adapter as adapter
from scripts.train_spora_ui_mode_adapter import make_cases, score


class UIModeAdapterDataTests(unittest.TestCase):
    def test_train_and_held_content_are_disjoint_and_cover_modes(self):
        groups = make_cases()
        train_questions = {row['question'] for row in groups['train']}
        held_questions = {row['question'] for row in groups['held']}
        self.assertFalse(train_questions & held_questions)
        self.assertEqual({row['mode'] for row in groups['train']}, {'text', 'ui', 'mixed'})
        self.assertEqual({row['mode'] for row in groups['held']}, {'text', 'ui', 'mixed'})
        self.assertEqual(len(groups['train']), 18)
        self.assertEqual(len(groups['held']), 9)

    def test_scoring_requires_mode_controls_actions_layout_and_seeded_prose(self):
        ui, mixed = [row for row in make_cases()['held'] if row['mode'] != 'text'][:2]
        self.assertTrue(score(ui, ui['answer'], True)['passed'])
        self.assertTrue(score(mixed, mixed['answer'], True)['passed'])
        self.assertFalse(score(ui, ui['answer'], False)['passed'])
        wrong = ui['answer'].replace(ui['labels'][0], '错项', 1)
        self.assertFalse(score(ui, wrong, True)['passed'])
        wrong_layout = ui['answer'].replace('"type":"row"', '"type":"col"')
        self.assertFalse(score(ui, wrong_layout, True)['passed'])
        plain_as_ui = dict(ui, mode='text', answer='随便回答')
        self.assertFalse(score(plain_as_ui, ui['answer'], True)['passed'])

    def test_text_requires_no_ui_and_exact_answer(self):
        row = next(row for row in make_cases()['held'] if row['mode'] == 'text')
        self.assertTrue(score(row, row['answer'], True)['passed'])
        self.assertFalse(score(row, row['answer'] + '\n```spora-ui\n{}\n```', True)['passed'])
        self.assertFalse(score(row, '错误答案', True)['passed'])

    def test_reference_rows_pass_and_mixed_prose_is_not_duplicated(self):
        for rows in make_cases().values():
            for row in rows:
                self.assertTrue(score(row, row['answer'], True)['passed'], row['id'])
                if row['mode'] == 'mixed':
                    self.assertEqual(row['answer'].count(row['meaning']), 1)
        mixed = make_cases()['held'][1]
        alternative = mixed['answer'].replace(mixed['meaning'], '现在就开始，稍后则要等一会儿。')
        result = score(mixed, alternative, True)
        self.assertTrue(result['passed'])
        self.assertTrue(result['needs_semantic_review'])
        self.assertFalse(score(mixed, alternative + '\n' + alternative, True)['passed'])

    def test_reject_ambiguous_fields_wrong_payload_extra_nodes_and_duplicate_actions(self):
        row = make_cases()['held'][0]
        raw = row['answer']
        duplicate = raw.replace('"intent":', '"intent":"错项","intent":', 1)
        self.assertNotEqual(raw, duplicate)
        self.assertFalse(score(row, duplicate, True)['passed'])
        for change in ('payload', 'action', 'node'):
            spec = adapter.extract_generative_ui(raw).spec.as_dict()
            children = spec['root']['children']
            actions = children[0]['actions']
            if change == 'payload':
                actions[0]['payload']['intent'] = row['labels'][1]
            elif change == 'action':
                actions.append(dict(actions[0], id='extra'))
            else:
                children.append({'id': 'extra', 'type': 'text', 'props': {'text': '多余'}})
            source = '```spora-ui\n' + json.dumps(spec) + '\n```'
            self.assertFalse(score(row, source, True)['passed'], change)

    def test_encoded_targets_are_one_dimensional_token_sequences(self):
        class Tokenizer:
            eos_token = '<eos>'
            eos_token_id = 3

            def __call__(self, text, **_kwargs):
                ids = [1, 2, 3]
                return {'input_ids': torch.tensor([ids]) if _kwargs.get('return_tensors') == 'pt' else ids}

        row = make_cases()['train'][0]
        with patch.object(adapter, 'closed_think_inputs',
                          return_value={'input_ids': torch.tensor([[4, 5]])}):
            encoded = adapter.encode_rows(Tokenizer(), [row])
        _, prompt, answer = encoded[0]
        self.assertEqual(tuple(prompt.shape), (2,))
        self.assertEqual(tuple(answer.shape), (3,))
        self.assertTrue(torch.equal(answer, torch.tensor([1, 2, 3])))
        tokenizer = Tokenizer()
        tokenizer.eos_token_id = 7
        with patch.object(adapter, 'closed_think_inputs',
                          return_value={'input_ids': torch.tensor([[4, 5]])}):
            with self.assertRaisesRegex(ValueError, 'Invalid target'):
                adapter.encode_rows(tokenizer, [row])

    def test_loss_slice_covers_each_target_token_and_backpropagates(self):
        class TinyModel:
            def __init__(self):
                self.table = torch.nn.Parameter(torch.randn(8, 10))

            def __call__(self, *, input_ids, use_cache):
                self.input_ids = input_ids
                return type('Output', (), {'logits': self.table[input_ids]})

        model = TinyModel()
        prompt = torch.tensor([1, 2, 3])
        answer = torch.tensor([4, 5, 6, 7])
        loss = adapter.sequence_loss(model, prompt, answer, device='cpu')
        self.assertEqual(tuple(model.input_ids.shape), (1, prompt.numel() + answer.numel() - 1))
        self.assertTrue(torch.isfinite(loss))
        expected = torch.nn.functional.cross_entropy(model.table[torch.tensor([3, 4, 5, 6])], answer)
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertIsNotNone(model.table.grad)
        self.assertGreater(float(model.table.grad.abs().sum()), 0.)


if __name__ == '__main__':
    unittest.main()
