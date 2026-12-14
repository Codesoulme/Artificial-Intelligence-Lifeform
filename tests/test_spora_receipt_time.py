import copy
import unittest

from scripts import audit_spora_receipt_time as study
from scripts import verify_spora_receipt_history as history


class ReceiptTimeTests(unittest.TestCase):
    def test_replay_with_later_correction_does_not_reveal_future_value(self):
        ledgers, plans = study.prepare()
        self.assertEqual((len(ledgers),len(plans)), (8,24))
        self.assertEqual(study.prepare(ledgers)[1], plans)
        for spec in plans:
            self.assertNotIn(spec['values'][2], spec['question'])
            self.assertIn(spec['values'][spec['day']], spec['question'])
            self.assertEqual(spec['values'][1-spec['day']] in spec['question'], spec['mode'] != 'selected')

    def test_valid_ledger_cannot_be_swapped_across_fixtures(self):
        ledgers, _ = study.prepare()
        with self.assertRaisesRegex(ValueError, 'fixture'):
            study.prepare(ledgers[::-1])
        altered = copy.deepcopy(ledgers)
        altered[0][0]['payload']['request']['value'] = 'wrong'
        with self.assertRaises(ValueError):
            study.prepare(altered)

    def test_prefix_against_incremental_history(self):
        ledgers, _ = study.prepare()
        for events in ledgers:
            # After withdrawal only yesterday survives, so a yesterday-first
            # prefix already matches the final view before today's report.
            differences = 2 if events[0]['event_id'] == 'fact-0' else 3
            self.assertEqual(history.compare(events,study.distinct),
                             dict(events=4, reads=4, end_of_day_different=differences))

    def test_cross_field_and_conflicting_evidence_are_rejected(self):
        def event(name, field, prior, signal):
            request = dict(entity='a', relation=field, value=name, reference=prior, signal=signal)
            return dict(event_id=name, payload=dict(request=request))
        start = event('x','home',None,None)
        with self.assertRaisesRegex(ValueError, 'scope'):
            history.decisions([start,event('y','job','x','change')], [])
        decision = dict(event='y', basis='x', review=None, signal='alias')
        with self.assertRaisesRegex(ValueError, 'Inconsistent'):
            history.decisions([start,event('y','home','x','change')], [dict(decisions=[decision])])
