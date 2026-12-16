import unittest

from scripts import check_spora_confirmation_order as order


class ConfirmationOrder(unittest.TestCase):
    def test_same_evidence(self):
        prompts = set()
        for names, job, target, (first, second, absent) in order.cases():
            self.assertEqual(first.split('\n',1)[1], absent)
            self.assertEqual(second.split('\n',1)[1], absent)
            self.assertEqual(order.prior.evidence(first)[0], names)
            self.assertEqual(order.prior.evidence(second)[0], names[::-1])
            self.assertIn(job+'负责人为'+target+'。', absent)
            prompts.update([first,second,absent])
        self.assertEqual(len(prompts), 72)

    def test_outcomes(self):
        answers = [(target+'。','other') for _,_,target,_ in order.cases() for i in range(3)]
        stats = order.summarize(answers)['counts']
        self.assertEqual(stats['named_all_views'],16)
        self.assertEqual(stats['unknown_all_views'],8)
        a,b = order.PAIRS[0]
        answers[6:8] = [(a,'other'),(b,'other')]
        answers[15] = (a,'other')
        answers[24:26] = [(a,'other')]*2
        answers[33] = ('李明。','other')
        answers[35] = ('未确认','truncated')
        result = order.summarize(answers)
        stats = result['counts']
        for key in ('different_wrong','first_each_time','one_correct','same_wrong','unresolved'):
            self.assertEqual(stats['unknown_'+key],1)
        self.assertEqual(stats['unknown_both_correct'],4)
        self.assertEqual(stats['absent_truncated'],1)
        self.assertEqual([i for i,_ in result['review']], [33,35])
        with self.assertRaises(ValueError):
            order.summarize(answers[:-1])
