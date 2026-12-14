from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import audit_spora_number_oracle as run
from scripts import audit_spora_number_context as context

torch = run.torch


class Tok:
    eos_token_id = 9

    def __len__(self):
        return 10

    def encode(self,text,**kwargs):
        return [1 if text=='<think>' else 2]

    def decode(self,tokens,**kwargs):
        return {():'',(1,):'<think>',(2,):'</think>'}.get(tuple(tokens),str(tokens))


class NumberOracleTests(unittest.TestCase):
    def test_routes_ignore_answer_key_and_do_not_use_test_fields(self):
        rows = run.examples()
        guesses = [dict(factored=2)]*len(rows)
        arms = run.assignments(guesses,rows)
        self.assertEqual(arms['predicted'],[2]*16)
        self.assertEqual(arms['parent'],[1]*16)
        self.assertEqual(arms['oracle'],[0,2,1,1]*4)
        other = [[f,t,q,'changed'] for f,t,q,_ in rows]
        self.assertEqual(run.assignments(guesses,other),arms)
        other[0][0] = 'count'
        changed = run.assignments(guesses,other)
        self.assertNotEqual(changed['oracle'],arms['oracle'])
        self.assertEqual(changed['predicted'],arms['predicted'])
        with self.assertRaises(ValueError):
            run.assignments(guesses[:-1],rows)

    def test_bounds_window_zero_rows_and_per_batch_padding(self):
        ratios = [[.2]*32+[0.]*2,[0.]*34]
        run.inspect_changes(ratios,[0,1],[34,12])
        for i,j,x in [(0,31,0.),(0,32,.1),(0,5,.21),(1,0,.1),(0,2,float('nan')),(0,2,-.1)]:
            invalid = deepcopy(ratios)
            invalid[i][j] = x
            with self.assertRaisesRegex(ValueError,'extent'):
                run.inspect_changes(invalid,[0,1],[34,12])
        with self.assertRaisesRegex(ValueError,'step'):
            run.inspect_changes([ratios[0],ratios[1][:12]],[0,1],[34,12])
        with self.assertRaisesRegex(ValueError,'Incomplete'):
            run.inspect_changes(ratios[:1],[0,1],[34,12])

    def test_instrumentation_encloses_edit_and_releases_on_failure(self):
        layer = torch.nn.Identity()
        model = SimpleNamespace(model=SimpleNamespace(layers={run.prior.LAYER:layer}))
        bank = torch.ones(3,2,5)
        bank[1].zero_()

        def decode(model,tok,prompts):
            for i in range(34):
                layer(torch.ones(2,3 if i==0 else 1,5))
            return [[3]*34,[4]*8]

        args = (model,None,[[1],[2]],bank,[2,1])
        with patch.object(run.prior.receipt,'run',decode):
            result = run.generate(*args)
        run.inspect_changes(result['measurements'],[2,1],[34,8])
        self.assertFalse(layer._forward_hooks)
        with patch.object(run.prior.receipt,'run',side_effect=RuntimeError('interrupted')):
            with self.assertRaisesRegex(RuntimeError,'interrupted'):
                run.generate(*args)
        self.assertFalse(layer._forward_hooks)

    def test_long_run_requires_same_prefix_and_preserves_closed_rows(self):
        short = [[3,2,4,9],[3]*256]
        original = {arm:dict(sequences=short) for arm in ('parent','predicted')}
        outputs = dict(parent=[short[0],short[1]+[2,4,9]],predicted=[short[0],[3]*512],context=[[5,2,4,9]])
        summary = context.compare(Tok(),outputs,original,[1,0],[1])
        self.assertEqual(summary['predicted'],dict(expanded=[1],truncated=[1],missing=[1]))
        self.assertEqual(summary['parent'],dict(expanded=[1],truncated=[],missing=[]))
        for index in (0,255):
            changed = deepcopy(outputs)
            changed['predicted'][1][index] = 5
            with self.assertRaisesRegex(ValueError,'prefix'):
                context.compare(Tok(),changed,original,[1,0],[1])
        with self.assertRaisesRegex(ValueError,'coverage'):
            context.compare(Tok(),outputs,original,[1,0],[0])
        with self.assertRaisesRegex(ValueError,'leaked'):
            context.compare(Tok(),outputs,original,[0,1],[0])

    def test_incomplete_context_and_invalid_finish_are_rejected(self):
        seqs = [[3,2,4,9]]
        original = {arm:dict(sequences=seqs) for arm in ('parent','predicted')}
        for bad in ([],[[3,2,4]],[[3,2,9,9]],[[3]*513],[[10,9]]):
            with self.assertRaises(ValueError):
                context.compare(Tok(),dict(parent=seqs,predicted=seqs,context=bad),original,[0],[0])

    def test_changed_prefix_is_distinct_from_changed_body(self):
        roles = dict(parent=[1,1],predicted=[0,1],oracle=[0,2])
        outputs = {name:dict(sequences=[[3,2,4,9],[3,2,5,9]],
                             measurements=[[0. if r==1 else .1]*4 for r in assigned])
                   for name,assigned in roles.items()}
        for name in ('oracle','predicted'):
            outputs[name]['sequences'][0][0] = 6
        outputs['oracle']['sequences'][1][2] = 8
        summary = run.summarize(Tok(),roles,outputs)
        self.assertEqual(summary['oracle']['changed'],[0,1])
        self.assertEqual(summary['oracle']['body'],[1])
        self.assertFalse(summary['predicted']['body'])
        for i in (0,1):
            changed = deepcopy(outputs)
            changed['predicted']['sequences'][i][2] = 7
            with self.assertRaisesRegex(ValueError,'Same action'):
                run.summarize(Tok(),roles,changed)
        with self.assertRaisesRegex(ValueError,'Missing arm'):
            run.summarize(Tok(),roles,dict(parent=outputs['parent']))
