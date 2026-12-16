from copy import deepcopy
import unittest

from scripts import probe_spora_dual_confirmation as probe
from scripts import score_spora_dual_confirmation as score


class DualConfirmation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.logs = [probe.branches(names) for names in probe.scenarios()]

    def test_independent_withdrawals_and_role_swaps(self):
        prompts, rows = probe.material(self.logs)
        self.assertEqual(len(set(prompts)),128)
        for start in range(0,128,32):
            for k in range(8):
                both, second, first, neither = [prompts[start+k+j].splitlines() for j in (24,8,16,0)]
                for i in (0,1):
                    a,b = (first,second) if both[i].startswith('录音') else (second,first)
                    self.assertEqual(both[i],a[i])
                    self.assertEqual(neither[i],b[i])
                    self.assertEqual(both[i].replace('仍有效','已撤销'),neither[i])
                self.assertEqual(both[2:],neither[2:])
        for i,r in enumerate(rows):
            self.assertEqual(r['start'],i*2)
            self.assertEqual(prompts[2*i].splitlines()[:2],prompts[2*i+1].splitlines()[:2])
            self.assertEqual(prompts[2*i].splitlines()[:2],prompts[(2*i)^2].splitlines()[:2])
            self.assertNotEqual(prompts[2*i],prompts[(2*i)^2])

    def test_wrong_branch_and_missing_records(self):
        logs = deepcopy(self.logs)
        logs[0][1],logs[0][2] = logs[0][2],logs[0][1]
        with self.assertRaises(ValueError):
            probe.material(logs)
        with self.assertRaises(ValueError):
            probe.material(self.logs[:-1])
        logs = deepcopy(self.logs)
        logs[0][0][-1]['payload']['request']['target'] = 'confirm0'
        with self.assertRaises(ValueError):
            probe.material(logs)

    def test_cross_scene_history(self):
        logs = deepcopy(self.logs)
        logs[0][1] = logs[1][1]
        with self.assertRaises(ValueError):
            probe.material(logs)

    def test_mention_is_not_assignment(self):
        names = ('唐舒','罗毅')
        for text in ('原为唐舒。','目前确认的配音负责人是罗毅。','不是唐舒。'):
            with self.assertRaises(ValueError):
                score.person(text,'录音',names)
        self.assertEqual(score.person('目前确认的录音负责人是罗毅。','录音',names),'罗毅')

    def test_complement_and_truncation(self):
        names = ('唐舒','罗毅')
        rows = {(names,0,0,0,0):dict(texts=['否。','未确认。','已经撤销。'],cut=[False]*3),
                (names,1,0,0,0):dict(texts=['是的，','唐舒。','是。'],cut=[True,False,False]),
                (names,1,0,1,0):dict(texts=['是的。','唐舒。','是的。'],cut=[False]*3)}
        counts = score.review(rows)
        for metric in ('complete_pairs','both_correct','joint_correct','status_cut','original_person'):
            self.assertEqual(counts[0][metric],1)
        self.assertEqual(counts[0]['both_yes'],0)
        self.assertEqual(counts[1]['both_yes'],1)
        self.assertEqual(counts[1]['both_correct'],0)

    def test_mismatched_questions_and_early_stop(self):
        prompts,_ = probe.material(self.logs)
        self.assertEqual(score.parse(prompts[:2])[2],0)
        with self.assertRaises(ValueError):
            score.parse([prompts[0],prompts[3]])
        with self.assertRaises(ValueError):
            score.check_stop(dict(tokens=[1],truncated=True),'是',16)
