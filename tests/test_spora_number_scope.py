from copy import deepcopy
import json
import unittest

from scripts import audit_spora_number_scope as run
from scripts import audit_spora_number_views as views

scope,torch = run.scope,run.torch


class ScopeTests(unittest.TestCase):
    def test_partition_preserves_training_width_without_held_out_rows(self):
        train,test = views.partition([[1],[2,3],[4]*11],2,5,9)
        self.assertEqual(train,[[1],[2,3]]+[[9]*5]*6)
        self.assertEqual(test,[[4]*11])
        with self.assertRaisesRegex(ValueError,'batch'):
            views.partition([[1,2],[3]],1,1,9)

    def test_masked_pool_is_invariant_to_padding_and_token_scale(self):
        hidden = torch.tensor([[[20.,-8.],[3.,0.],[0.,1.]]])
        mask = torch.tensor([[0,1,1]])
        result = views.pool(hidden,mask)
        self.assertTrue(torch.allclose(result,torch.tensor([[.5**.5,.5**.5]])))
        self.assertTrue(torch.equal(result,views.pool(hidden[:,1:],mask[:,1:])))
        with self.assertRaises(ValueError):
            views.pool(hidden,torch.zeros_like(mask))

    def test_fresh_views_share_only_training_inputs(self):
        original, fresh = run.examples(),views.examples()
        self.assertEqual(original[:108],fresh[:108])
        self.assertFalse({r['question'] for r in original}&{r['question'] for r in fresh[108:]})
        self.assertEqual(run.replay(fresh,run.simulate(original))[2],run.replay(original,run.simulate(original))[2])

    def test_same_features_give_same_merged_and_single_view(self):
        rows = [dict(group=g,question=g,field=f,task=t) for g,f,t in [
            ('alpha','code','total'),('beta','count','gap'),('first','code','total'),('second','other','other')]]
        x = torch.tensor([[1.,0.],[0.,1.],[1.,0.],[0.,1.]])
        results,_ = views.evaluate(rows,dict(last=x,mean=x,middle=x),run.simulate(rows))
        for key,values in results['predictions'].items():
            self.assertEqual(values,results['predictions']['last'],key)

    def test_direction_requires_both_missing_count_and_relevant_question(self):
        for field in scope.FIELDS:
            for task in scope.TASKS:
                expected = {('code','gap'):0,('code','total'):0,
                            ('undefined','gap'):2,('undefined','total'):2}.get((field,task),1)
                self.assertEqual(scope.target(field,task),expected)
                for direct in range(3):
                    result = scope.decide(field,task,direct)
                    self.assertEqual(result['consensus'],expected if direct==expected else 1)
        with self.assertRaises(ValueError):
            scope.target('missing','total')
        with self.assertRaises(ValueError):
            scope.decide('code','total',True)

    def test_matching_fixture_and_confusable_negatives(self):
        rows = run.examples()
        self.assertEqual(len(rows),252)
        for group in run.TEST:
            test = [r for r in rows if r['group']==group]
            self.assertEqual(len(test),64)
            self.assertEqual(sum(scope.target(r['field'],r['task'])!=1 for r in test),16)
            self.assertEqual(sum(r['native'] for r in test),8)
            targets = [r['question'] for r in test if r['field']=='code' and r['task']=='gap']
            other = [r['question'] for r in test if r['field']=='code' and r['task']=='other']
            self.assertEqual([sum(q in t for t in other) for q in targets],[2]*4)
        data = json.loads(run.DATA.read_text(encoding='utf-8'))
        data['first']['items'][0][1] = data['alpha']['items'][0][1]
        with self.assertRaisesRegex(ValueError,'Overlap'):
            run.fixtures(data)

    def test_ledger_partitions_exact_reversal_and_foreign_history(self):
        rows = run.examples()
        events = run.simulate(rows)
        states = run.replay(rows,events)
        self.assertEqual(len(events),216)
        self.assertEqual([len(s) for s in states],[0,44,108,64,0])
        self.assertEqual(set(states[3]),set(states[2])-set(states[1]))
        self.assertFalse(set(states[2]) & {r['question'] for r in rows if r['group'] not in run.TRAIN})
        alternative = deepcopy(rows)
        alternative[0]['question'] = rows[-1]['question']
        with self.assertRaisesRegex(ValueError,'Foreign'):
            run.replay(rows,run.simulate(alternative))
        with self.assertRaises(ValueError):
            run.replay(rows,events[:-1])
        events[0]['payload']['field'] = 'count'
        with self.assertRaises(ValueError):
            run.replay(rows,events)

    def test_test_labels_affect_metrics_but_not_fit_or_actions(self):
        class Reader:
            def read(self,x):
                return dict(local=0)

        rows = [dict(group=g,question=g,field=f,task=t) for g,f,t in [
            ('alpha','code','total'),('beta','count','gap'),('first','code','total')]]
        x = torch.tensor([[1.,0.],[0.,1.],[1.,0.]])
        events = run.simulate(rows)
        before,weights = run.rebuild(rows,x,events,Reader())
        rows[-1]['task'] = 'lookup'
        after,new = run.rebuild(rows,x,events,Reader())
        self.assertTrue(all(torch.equal(w,new[k]) for k,w in weights.items()))
        self.assertEqual(before[2]['predictions'],after[2]['predictions'])
        self.assertEqual(before[2]['scores']['first']['consensus_hit'],1)
        self.assertEqual(after[2]['scores']['first']['consensus_extra'],1)
        self.assertEqual(before[0],before[-1])
        self.assertEqual(before[-1]['predictions'][0]['consensus'],scope.OFF)

    def test_rejection_of_invalid_features(self):
        for x in [torch.ones(2,3),torch.ones(0,3),torch.tensor([[float('nan')]])]:
            with self.assertRaises(ValueError):
                scope.route(None,x)

    def test_stale_or_short_inactive_sequence_rejected(self):
        class Tok:
            eos_token_id = 9

            def __len__(self):
                return 10

        outputs = dict(fresh_parent=[[1,9]]*16,scoped=[[2,9]]*32)
        with self.assertRaisesRegex(ValueError,'Inactive'):
            run.compare(Tok(),[1]*32,outputs,[[1,9]]*16)
        outputs['scoped'] = []
        with self.assertRaises(ValueError):
            run.compare(Tok(),[1]*32,outputs,[[1,9]]*16)
