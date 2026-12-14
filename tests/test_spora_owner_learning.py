from copy import deepcopy
import unittest

import torch

from spora.research_owner_learning import LocalRoles, OwnerReviews, enrolled_owner, split


class OwnerLearningTests(unittest.TestCase):
    def setUp(self):
        self.book = OwnerReviews()
        self.obs = dict(source='user_statement',statement='小唐转述小顾的近况：搬家了。',
                        mentions=['小顾','小唐'], field='residence',effective='2025-05-01')
        self.book.submit('s','2025-05-02','observe',**self.obs)

    def confirm(self, receipt, person, day=3, target='s', previous=None):
        return self.book.submit(receipt,f'2025-05-{day:02d}','confirm',source='user_confirmation',
                                person=person,target=target,previous=previous)

    def test_revision_revoke_replay_and_reconfirm(self):
        self.confirm('a','小唐')
        self.confirm('b','小顾',4,previous='a')
        self.book = OwnerReviews.replay(self.book.ledger.ledger_events)
        self.book.submit('u','2025-05-05','revoke',source='user_undo',target='s',previous='b')
        self.assertFalse(self.confirm('b','小顾',4,previous='a'))
        self.assertEqual(self.book.support(),{})
        self.assertEqual(self.book.support(known_by='2025-05-03'),{'甲转述乙的近况':(0,('a',))})
        self.assertEqual(self.book.support(known_by='2025-05-04'),{'甲转述乙的近况':(1,('b',))})
        with self.assertRaises(ValueError):
            self.confirm('late','小唐',6,previous='a')
        self.confirm('fresh','小顾',7,previous='u')
        self.assertEqual(self.book.support(),{'甲转述乙的近况':(1,('fresh',))})

    def test_conflicting_evidence_cannot_be_a_shared_label(self):
        self.book.submit('t','2025-05-02','observe',**dict(self.obs,statement='小顾转述小唐的近况：没动。'))
        self.confirm('a','小顾')
        self.confirm('b','小顾',target='t')
        self.assertEqual(self.book.support(),{})
        self.confirm('c','小唐',4,target='t',previous='b')
        self.assertEqual(self.book.support(),{'甲转述乙的近况':(1,('a','c'))})

    def test_reject_invalid_evidence_atomically(self):
        for action in [lambda:self.confirm('x','旁人'),lambda:self.confirm('x','小顾',1),
                       lambda:self.book.submit('x','2025-05-04','confirm',target='s',source='model_inference',person='小唐'),
                       lambda:self.book.submit('s','2025-05-02','observe',**dict(self.obs,field='occupation')),
                       lambda:self.book.submit('x','2025-05-04','revoke',target='s',source='user_undo')]:
            with self.assertRaises(ValueError):
                action()
        self.assertEqual(self.book.ledger.ledger_event_count,1)
        self.assertFalse(self.book.support())

    def test_receipts_are_not_mutable_by_caller(self):
        self.obs['mentions'].clear()
        rows = deepcopy(self.book.ledger.ledger_events)
        self.assertEqual(OwnerReviews.replay(rows).ledger.ledger_events,rows)
        rows[0]['payload']['statement']='changed'
        with self.assertRaises(ValueError):
            OwnerReviews.replay(rows)

    def test_never_substitute_a_registered_bystander_for_an_unknown_person(self):
        part, = split(self.obs['statement'],self.obs['mentions'])
        for directory in [{'小唐':['a']},{'小唐':['a'],'小顾':['b','c']}]:
            self.assertIsNone(enrolled_owner(part,1,directory))
            self.assertIsNone(enrolled_owner(part,2,directory))
            self.assertEqual(enrolled_owner(part,0,directory),'a')

    def test_projection_and_locality(self):
        anchors = torch.eye(4)[:2]
        base = torch.zeros(4,3)
        x = torch.tensor([.6,0.,.8,0.])
        edit = LocalRoles(base,anchors,{'a':x},{'a':(1,('r',))})
        self.assertEqual(edit.read(x)['local'],1)
        self.assertEqual(edit.read(x)['parent'],0)
        self.assertTrue(torch.equal(edit.bank.read(anchors),torch.zeros(2,3)))
        self.assertIsNone(edit.read(anchors[0])['nearest_key'])
        self.assertEqual(LocalRoles(base,anchors,{},{}).read(x)['local'],0)

    def test_no_update_when_all_directions_protected(self):
        edit = LocalRoles(torch.eye(3),torch.eye(3),{'a':torch.eye(3)[0]},{'a':(1,('r',))})
        self.assertIsNone(edit.bank)
        with self.assertRaises(ValueError):
            edit.read(torch.zeros(3))
