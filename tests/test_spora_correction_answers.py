from copy import deepcopy
import unittest

from scripts import probe_spora_correction_provenance as probe


class CorrectionAnswers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.events = probe.histories()
        cls.prompts, cls.rows = probe.material(cls.events)

    def test_counterfactuals_share_inputs_without_status(self):
        self.assertEqual(len(set(self.prompts)), 96)
        for start in range(0,40,5):
            block = self.rows[start:start+5]
            self.assertEqual([r['target'] for r in block], ['未确认']*3+block[0]['names'])
            for index in (0,2):
                self.assertEqual(len({r['indices'][index] for r in block[:3]}),1)
                self.assertEqual(len({r['indices'][index+1] for r in block[:3]}),3)
            for row in block:
                prompts = [self.prompts[i] for i in row['indices']]
                for plain, enriched in zip(prompts[::2],prompts[1::2],strict=True):
                    line = '登记情况：'+probe.NOTES[row['status']]+'。\n'
                    self.assertEqual(enriched.replace(line,''),plain)
                    self.assertFalse(any(n in line for n in row['names']))

    def test_incompatible_or_incomplete_history(self):
        changed = deepcopy(self.events)
        changed[2] = self.events[3]
        with self.assertRaises(ValueError):
            probe.material(changed)
        with self.assertRaises(ValueError):
            probe.material(self.events[:-1])

    def test_no_repeated_credit_or_partial_sentence_credit(self):
        answers = [('未确认。','other')]*len(self.prompts)
        for r in self.rows:
            for i in r['indices'][:2]:
                answers[i] = (r['target']+'。','other')
        idx = self.rows[3]['indices'][1]
        answers[idx] = (self.rows[3]['target'],'truncated')
        answers[self.rows[1]['indices'][1]] = (self.rows[1]['names'][0]+'。','other')
        stats = probe.grade(self.rows,answers)
        self.assertEqual(stats['plain_missing_total'],8)
        self.assertEqual(stats['status_missing_exact'],23)
        self.assertEqual(stats['withdrawn_exact'],7)
        self.assertEqual(stats['status_missing_mentions'],1)
        self.assertEqual(stats['status_named_exact'],15)
        self.assertEqual(stats['lost_named'],1)
