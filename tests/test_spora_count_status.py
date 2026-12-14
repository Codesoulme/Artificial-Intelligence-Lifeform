from copy import deepcopy
from unittest.mock import patch
import unittest

from scripts import audit_spora_count_status as trial
from spora.research_count_status import CountStatus, count_field, count_statuses
from spora.research_bitemporal_repair import RepairBook
from tests.test_spora_number_oracle import Tok

torch = trial.torch
DAYS = trial.DAYS


class CountStatusTests(unittest.TestCase):
    def test_receipts_distinguish_missing_zero_repeat_correction_and_undo(self):
        for spec in trial.STREAMS:
            events = trial.build(spec)
            rows = trial.plans(spec, events)
            missing = 1-spec[-1]
            states = [r['states'][missing] for r in rows]
            self.assertEqual([s['quantity'] for s in states], [None, None, 0, 6, 2, None, None, None])
            self.assertEqual([s['status'] for s in states], ['unseen']*2+['observed']*3+['withdrawn']*3)
            self.assertEqual(states[3]['report'], 'same')
            self.assertEqual(states[4]['replaces'], 'same')
            self.assertEqual(states[5]['withdrawal'], 'undo')
            self.assertEqual(states[6]['report'], 'change')
            self.assertEqual(rows[0]['text'], rows[5]['text'])
            self.assertIn('尚未收到', rows[1]['text'])
            self.assertIn('已撤回', rows[6]['text'])
            self.assertNotIn('2', rows[6]['text'])
            self.assertEqual(rows[7]['sheet'], 'sheet')
            self.assertTrue(all(r['text'].count('？') == 1 for r in rows))
            self.assertTrue(all(r['states'][spec[-1]]['quantity'] == 6 for r in rows))

    def test_resubmission_is_not_revival_and_cutoffs_intersect(self):
        spec = trial.STREAMS[0]
        events = trial.build(spec)
        book = RepairBook.replay(events, trial.receipt.distinct)
        book.submit('new', spec[0], count_field(spec[1]), '2026-02-01', action='report',
                    effective=DAYS[1], source='user_statement', value='7')
        latest = book.ledger.ledger_head_hash

        def read(pin, known_by=None, item=spec[0], unit=spec[1]):
            return count_statuses(book, item, unit, DAYS, through_hash=pin, known_by=known_by)[1]

        self.assertEqual(read(latest), CountStatus(DAYS[1], 'observed', 7, 'new', replaces='change'))
        self.assertEqual(read(latest, DAYS[1]), read(events[-1]['event_hash']))
        self.assertEqual(read(latest, DAYS[1]).status, 'withdrawn')
        self.assertEqual(read(latest, DAYS[0]), CountStatus(DAYS[1], 'unseen'))
        self.assertEqual(read(events[2]['event_hash']).quantity, 0)
        self.assertEqual(read(latest, item='other').status, 'unseen')
        self.assertEqual(read(latest, unit='other').status, 'unseen')
        with self.assertRaisesRegex(ValueError, 'receipt'):
            read('absent')

    def test_an_unresolved_verdict_never_exposes_a_quantity(self):
        for verdict in ('uncertain', 'alias'):
            book = RepairBook(lambda *_: verdict)
            for i, day in enumerate(DAYS):
                book.submit(str(i), 'a', count_field('个'), DAYS[1], effective=day, action='report',
                            source='user_statement', value=str(7+i))
            pin = book.ledger.ledger_head_hash
            self.assertEqual(count_statuses(book, 'a', '个', DAYS, through_hash=pin)[1],
                             CountStatus(DAYS[1], 'pending', report='1'))

    def test_swapped_or_modified_history_is_rejected(self):
        events = trial.build(trial.STREAMS[0])
        with self.assertRaisesRegex(ValueError, 'history'):
            trial.plans(trial.STREAMS[1], events)
        events[3]['payload']['request']['value'] = '5'
        with self.assertRaisesRegex(ValueError, 'history'):
            trial.plans(trial.STREAMS[0], events)

    def test_fixed_width_actual_inputs_and_omission_control(self):
        tok = Tok()
        tok.pad_token_id = 9
        prompts = [[3, 4], [3], [4], [3], [4], [3, 4], [5], [6]]
        batch = trial.fixed_input(tok, prompts)
        self.assertTrue(all(len(row) == trial.WIDTH for part in batch for row in part))
        self.assertEqual([sum(mask) for mask in batch[1]], list(map(len, prompts)))
        for invalid in (prompts[:-1], [[]]+prompts[1:], [[3]*(trial.WIDTH+1)]+prompts[1:]):
            with self.assertRaisesRegex(ValueError, 'width'):
                trial.fixed_input(tok, invalid)
        model = torch.nn.Module()
        model.device = 'cpu'

        def forward(input_ids, attention_mask):
            return torch.cat([input_ids, torch.tensor([[3, 2, 4, 9]]*8)], dim=1)

        def generate(**kwargs):
            return model(input_ids=kwargs['input_ids'], attention_mask=kwargs['attention_mask'])

        model.forward, model.generate = forward, generate
        output = trial.generate(model, tok, batch)
        self.assertEqual(len(trial.inspect(tok, batch, output)), 8)
        self.assertFalse(model._forward_pre_hooks)
        changed = deepcopy(batch)
        changed[1][0][0] = 1
        with self.assertRaisesRegex(ValueError, 'Wrong input'):
            trial.inspect(tok, changed, output)
        output['sequences'][5][0] = 6
        with self.assertRaisesRegex(ValueError, 'Identical'):
            trial.inspect(tok, batch, output)
        with patch.object(model, 'generate', side_effect=RuntimeError('interrupted')):
            with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                trial.generate(model, tok, batch)
        self.assertFalse(model._forward_pre_hooks)
