import unittest
from unittest.mock import Mock, patch

import torch

from scripts import deepseek_spora_runtime_chat as runtime
from scripts.open_base_baseline import INDIVIDUAL, INDIVIDUAL_SHA, sha
from spora.growing import load
from spora.integrated_open_base import IntegratedOpenBase, NativeSPORAMemoryReader
from spora.internal_memory import enable_event_key_index, enable_independent_provenance, observe_sourced
from spora.memory_reply import MemoryReplyAdapter
from spora.sleep_memory import history_site
from tests.test_deepseek_memory_page_selection import FakeOrganism
from tests.test_integrated_open_base import Base


def structural_chat(organism, state, decoder):
    tokenizer = Mock(pad_token_id=0, eos_token_id=2)
    tokenizer.return_value.input_ids = torch.tensor([[3]])
    tokenizer.return_value.to.return_value = {'input_ids': torch.tensor([[4]])}
    chat = runtime.SporaChat(organism, tokenizer, decoder, organism, state, (None,) * 5)
    chat.structured_memory_answer = Mock(return_value=None)
    chat._free_messages = Mock(return_value=[])
    chat.structural_bases = chat.bases
    # Preserve a soft address distinct from the exact basis row for current reads.
    soft = tuple(torch.nn.functional.normalize(site[1:2] + .05 * site[2:3], dim=-1)
                 for site in chat.bases)
    chat.structural_selector = Mock(return_value=soft)
    return chat, soft


def ask(chat, marker):
    with patch('scripts.deepseek_pooled_address.extract', return_value=(torch.zeros(1), torch.ones(1))), \
            patch.object(runtime, 'render_chat_text', return_value='test'):
        return chat.structural_memory_answer(f'对象1{marker}喝什么？', max_new_tokens=1)


class RuntimeMemoryReadSelectionTests(unittest.TestCase):
    def setUp(self):
        self.organism = FakeOrganism()
        self.state = type('State', (), {'cursor': 130, 'pages': [None, None, None]})()

    def test_current_and_history_share_the_selected_key_and_event(self):
        evidence = torch.tensor([[0.2, 0.8]])
        for mode, event, expected_mode, expected_time, expected_slot in (
                ('current', None, 0, 0, 0), ('past', 64, 1, 64, 2), ('later', 129, 1, 129, 3)):
            with self.subTest(mode=mode), patch.object(runtime, 'query', return_value=evidence) as query:
                args, actual = runtime._prepare_memory_read(self.organism, self.state, 1, mode, event)
                self.assertIs(args['memory_state'], self.state)
                self.assertEqual(args['memory_slots'].tolist(), [expected_slot])
                self.assertIs(actual, evidence)
                organism, state, keys, modes, times = query.call_args.args
                self.assertIs(organism, self.organism)
                self.assertIs(state, self.state)
                self.assertEqual((keys.tolist(), modes.tolist(), times.tolist()),
                                 ([1], [expected_mode], [expected_time]))

    def test_invalid_selection_does_not_query(self):
        for mode, event in (('unknown', 0), ('current', 0), ('past', None), ('later', -1),
                            ('past', True), ('past', 130)):
            with self.subTest(mode=mode, event=event), patch.object(runtime, 'query') as query:
                with self.assertRaises(ValueError):
                    runtime._prepare_memory_read(self.organism, self.state, 1, mode, event)
                query.assert_not_called()

    def test_structural_decoder_receives_event_address_and_evidence(self):
        decoder = Mock()
        decoder.generate.return_value = torch.tensor([[4, 3]])
        chat, soft = structural_chat(self.organism, self.state, decoder)
        evidence = torch.tensor([[.1, .9]])
        for marker, event, slot in [('现在', None, 0), ('以前', 64, 2), ('后来', 129, 3)]:
            selection = {'status': 'experimental_candidate', 'event_time': event}
            with self.subTest(event=event), patch.object(runtime, 'select_event', return_value=selection), \
                    patch.object(runtime, 'query', return_value=evidence) as query:
                result = ask(chat, marker)
                self.assertEqual((result['predicted_key'], result['event_time']), (1, event))
                inputs = decoder.generate.call_args.kwargs
                self.assertIs(inputs['memory_output_logits'], evidence)
                self.assertEqual(query.call_args.args[-1].item(), event or 0)
                self.assertEqual(inputs['memory_slots'].item(), slot)
                expected = soft if event is None else (torch.tensor([[float(event % 64)]]),) * 2
                torch.testing.assert_close(tuple(inputs['memory_addresses']), expected)

    @unittest.skipUnless(INDIVIDUAL.is_file(), 'Local trained SPORA checkpoint required')
    @torch.no_grad()
    def test_trained_addresses_reach_both_integrated_layers(self):
        from scripts.spora_unknown_state_probe import fresh_controlled_state

        self.assertEqual(sha(INDIVIDUAL), INDIVIDUAL_SHA)
        model, _, _ = load(INDIVIDUAL, 'cpu')
        model.eval()
        state = enable_event_key_index(model, fresh_controlled_state(model))
        state = enable_independent_provenance(model, state)
        for time, (key, value) in enumerate(((1, 1), (2, 2), (1, 3))):
            state, _ = observe_sourced(model, state, key, value, 'direct', 1., time)

        # Exercise the real snapshot and layer wrappers without the language weights.
        base = Base()
        reader = NativeSPORAMemoryReader(8, model.config.memory_width, 1.)
        decoder = IntegratedOpenBase(base, reader, (0, 2), MemoryReplyAdapter(17, 9, steps=2, rank=4))
        chat, soft = structural_chat(model, state, decoder)
        chat.tokenizer.return_value.to.return_value = {'x': torch.zeros(1, 1, 8),
                                                       'input_ids': torch.tensor([[4]])}
        for marker, event, value in [('以前', 0, 1), ('后来', 2, 3), ('现在', None, 3)]:
            with patch.object(reader, 'forward', wraps=reader.forward) as reads:
                result = ask(chat, marker)
            self.assertEqual((result['event_time'], result['memory_value_index']), (event, value))
            self.assertEqual([call.args[2] for call in reads.call_args_list], [0, 1])
            keys = torch.tensor([1])
            modes = torch.ones_like(keys)
            for call in reads.call_args_list:
                _, (matrix,), index, actual = call.args
                with self.subTest(event=event, site=index):
                    if event is None:
                        expected, bank = soft[index], state.current[index]
                    else:
                        _, bound = model.representation(keys, modes, torch.tensor([event]))
                        expected = model.memory_address(model.memories[index], bound, keys, modes)
                        bank = history_site(state.pages[0], index)[0]
                        self.assertFalse(torch.allclose(expected, soft[index]))
                    torch.testing.assert_close(matrix, bank)
                    torch.testing.assert_close(actual, expected)


if __name__ == '__main__':
    unittest.main()
