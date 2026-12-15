import json
import unittest

import torch

from scripts import audit_spora_ui_semantics as semantics
from scripts import verify_spora_ui_factors as verify


class FactorTests(unittest.TestCase):
    def test_order_bias_and_tie(self):
        def margin(question, first, second):
            return 10 + (1 if first == question else -1)

        pair = ('one', 'two')
        self.assertEqual(verify.result(semantics.dual(margin, 'one', pair)), 0)
        self.assertEqual(verify.result(semantics.dual(margin, 'one', pair[::-1])), 1)
        self.assertIsNone(verify.result(semantics.dual(margin, 'unknown', pair)))
        with self.assertRaises(ValueError):
            verify.result(dict(forward=1, reverse=1, difference=1))

    def test_wrong_mapping_cannot_hide_wrong_state(self):
        intents = [dict(request=text, change=k, match=dict(forward=0, reverse=0, difference=0))
                   for pair in semantics.factors.TEST for k, text in enumerate(pair)]
        record = dict(intents=intents, rows={}, summary={})
        for split, controls in [('previous', semantics.factors.NEW), ('fresh', semantics.FRESH)]:
            values = {}
            for name, buttons, states, descriptions in controls:
                values.update(zip(buttons, (1., -1.)))
                values.update(zip(states, (-1., 1.)))
                values.update(zip(descriptions, (-1., 1.)))

            def margin(question, first, second):
                # Always pick the second catalog state, regardless of presentation order.
                return values[first]

            rows = semantics.evaluate(margin, lambda text: torch.tensor([values[text]]), controls)
            record['rows'][split] = rows
            for kind in ('literal', 'paraphrase'):
                record['summary'][split + '_' + kind] = semantics.summarize(
                    [r for r in rows if r['kind'] == kind], intents)
        data = json.loads(json.dumps(record))
        result = verify.verify_semantics(data)['fresh_paraphrase']
        self.assertEqual(len(result['cancellation']), len(semantics.FRESH))
        self.assertEqual(result['consistent_action'], 0)
        data['rows']['fresh'][0]['target'] = 0
        with self.assertRaises(ValueError):
            verify.verify_semantics(data)
