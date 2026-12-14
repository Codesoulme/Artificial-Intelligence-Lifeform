from contextvars import Context
from copy import deepcopy
import unittest

from scripts import audit_spora_number_transfer as run
from scripts.inspect_spora_number_scope import coverage

torch, transfer = run.torch, run.transfer


class NumberTransferTests(unittest.TestCase):
    def setUp(self):
        self.layer = torch.nn.Identity()
        self.inputs = torch.ones(3,4,5)
        self.support = {f'q{i}':(i%3,f'event{i}') for i in range(6)}
        self.contrasts = {f'event{i}':torch.full((2,5),float(i)) for i in range(6)}
        self.bank = transfer.directions(self.support,self.contrasts)

    def edit(self,roles=(0,1,2)):
        return transfer.intervene(self.layer,self.bank,roles,steps=2,gain=1.,limit=.2)

    def test_center_control_and_rebuild_on_partial_revocation(self):
        self.assertIsNone(transfer.directions({},self.contrasts))
        self.assertTrue(torch.equal(self.bank[:,0,0],torch.tensor([-1.,0.,1.])))
        self.support.pop('q3')
        partial = transfer.directions(self.support,self.contrasts)
        self.assertTrue(torch.equal(partial[:,0,0],torch.tensor([-2.5,0.,1.])))
        self.contrasts['event3'].fill_(float('nan'))
        self.assertTrue(torch.equal(partial,transfer.directions(self.support,self.contrasts)))
        self.contrasts['event0'].fill_(float('nan'))
        with self.assertRaisesRegex(ValueError,'contrast'):
            transfer.directions(self.support,self.contrasts)

    def test_neutral_batch_row_scope_norm_bound_and_end_of_window(self):
        self.bank[:,1].neg_()
        next_step = self.inputs[:,:1]
        with self.edit():
            self.assertIs(Context().run(self.layer,self.inputs),self.inputs)
            first = self.layer(self.inputs)
            self.assertTrue(torch.equal(first[:,:-1],self.inputs[:,:-1]))
            self.assertTrue(torch.equal(first[1],self.inputs[1]))
            self.assertTrue(torch.allclose(first[:,-1,0],torch.tensor([.8,1.,1.2])))
            self.assertTrue(torch.allclose(self.layer(next_step)[:,0,0],torch.tensor([1.2,1.,.8])))
            self.assertIs(self.layer(next_step),next_step)
        self.assertIs(self.layer(self.inputs),self.inputs)
        self.assertTrue(torch.all(self.inputs==1))

    def test_scope_excludes_siblings_and_never_fits_test_distances(self):
        train = torch.tensor([[1.,0.],[1.,0.],[.8,.6],[.8,.6]])
        queries = torch.tensor([[1.,0.],[-1.,0.]])
        floor,_,accepted = coverage(train,'aabb',queries)
        self.assertAlmostEqual(floor,.8)
        self.assertEqual(accepted,[True,False])
        self.assertEqual(coverage(train,'aabb',queries[1:])[0],floor)
        with self.assertRaises(ValueError):
            coverage(train,'aaaa',queries)
        with self.assertRaises(ValueError):
            coverage(train,'aabb',queries*2)

    def test_exception_and_nested_call_release_hooks(self):
        with self.assertRaisesRegex(ValueError,'stable batch'):
            with self.edit():
                self.layer(self.inputs)
                self.layer(self.inputs)
        self.assertFalse(self.layer._forward_hooks)
        with self.edit():
            with self.assertRaisesRegex(ValueError,'Invalid intervention'):
                with self.edit():
                    pass
            self.layer(self.inputs)
        self.assertFalse(self.layer._forward_hooks)
        with self.assertRaisesRegex(ValueError,'did not run'):
            with self.edit():
                pass
        self.assertFalse(self.layer._forward_hooks)

    def test_test_inputs_have_no_calibration_notes_and_are_disjoint(self):
        rows = run.cases()
        train = run.study.cases()
        self.assertEqual(len({r['question'] for r in rows}),16)
        self.assertFalse({r['question'] for r in rows} & {r['question'] for r in train})
        for row in rows:
            self.assertFalse(any(note in row['question'] for note in run.NOTES))
        self.assertEqual([r['label'] for r in rows],[0,1,2]*4+[None]*4)
        self.assertEqual([r['pair'] for r in rows[:12:3]],['95','33','72','66'])

    def test_swapping_preserves_marginals_without_using_test_labels(self):
        class Reader:
            base = torch.zeros(5,3)

            def read(self,x):
                return dict(local=int(x[0]))

        roles = [2,1,0]*4+[1,1,0,2]
        data = dict(delta=torch.stack(list(self.contrasts.values())),
                    features=torch.tensor(roles)[:,None].expand(16,5))
        _, arms = run.routes([{},None,self.support,{}],Reader(),data)
        self.assertEqual(arms['learned'][1],roles)
        self.assertCountEqual(arms['swapped'][1],roles)
        self.assertNotEqual(arms['swapped'][1],roles)
        self.assertIsNone(arms['revoked'][0])
        self.assertIs(arms['learned'][0],arms['swapped'][0])

    def test_reject_changed_inactive_or_rolled_back_generation(self):
        class Tokenizer:
            eos_token_id = 9

            def __len__(self):
                return 10

            def encode(self,text,**kwargs):
                return [1 if text=='<think>' else 2]

            def decode(self,tokens,**kwargs):
                return {(1,):'<think>',(2,):'</think>'}.get(tuple(tokens),'text')

        arms = dict(parent=(None,[1]),learned=(self.bank,[1]),revoked=(None,[1]))
        outputs = {key:[[3,2,4,9]] for key in arms}
        self.assertEqual(run.summary(Tokenizer(),arms,outputs)['learned']['changed'],[])
        for arm in ('learned','revoked'):
            edited = deepcopy(outputs)
            edited[arm][0][2] = 7
            with self.assertRaises(ValueError):
                run.summary(Tokenizer(),arms,edited)
