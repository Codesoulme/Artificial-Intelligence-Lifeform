import unittest
from tokenizers import Tokenizer

from scripts import probe_spora_temporal_labels as probe
from scripts.score_spora_temporal_labels import classify


class TemporalLabels(unittest.TestCase):
    def test_views_and_receipts_are_crossed_once(self):
        events = probe.generated_events()
        rows = probe.material(events)
        self.assertEqual(len(events),4)
        self.assertTrue(all(len(pair)==2 for pair in events))
        self.assertEqual(len(rows),64)
        self.assertEqual(len({row['prompt'] for row in rows}),64)
        self.assertEqual({row['view'] for row in rows},
                         {'snapshot','timeline','neutral_labels','temporal_labels'})
        self.assertEqual({row['as_of'] for row in rows},{probe.TIMES[1]})
        tokenizer = Tokenizer.from_file(str(probe.runner.loader.MODEL/'tokenizer.json'))
        lengths = {(tuple(row['names']),tuple(row['active']),row['target'],row['view']):
                   len(tokenizer.encode(row['prompt'],add_special_tokens=False).ids) for row in rows}
        for key,length in lengths.items():
            if key[-1] == 'neutral_labels':
                self.assertEqual(length,lengths[key[:-1]+('temporal_labels',)])

    def test_withdrawal_label_attaches_only_to_withdrawn_confirmation(self):
        for names,active,log in probe.scenarios(probe.generated_events()):
            plain = probe.chronology(log,names,active,None)
            neutral = probe.chronology(log,names,active,'neutral')
            tagged = probe.chronology(log,names,active,'temporal')
            self.assertEqual(len(plain),3)
            self.assertEqual(sum('撤回' in line for line in plain),1)
            self.assertEqual(sum('〔历史〕' in line for line in tagged),1)
            self.assertEqual(sum('〔当前〕' in line for line in tagged),1)
            self.assertEqual(sum('〔记录〕' in line for line in neutral),2)

    def test_state_categories_do_not_infer_validity_from_unconfirmed(self):
        self.assertEqual(classify('录音负责人状态是有效。',False,'录音'),'active')
        self.assertEqual(classify('录音负责人状态是已确认。',False,'录音'),'active')
        self.assertEqual(classify('确认状态为未确认。',False,'录音'),'unknown')
        self.assertEqual(classify('录音负责人状态是已撤回。',False,'录音'),'withdrawn')
        self.assertEqual(classify('已确认，但目前已撤回。',False,'录音'),'conflict')
        self.assertEqual(classify('A',False,'配音'),'unclassified')


if __name__ == '__main__':
    unittest.main()
