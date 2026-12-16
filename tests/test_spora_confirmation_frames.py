import unittest

from scripts.score_spora_confirmation_frames import classify, expected_keys, parse


class ConfirmationFrames(unittest.TestCase):
    def test_factorial_design_size(self):
        self.assertEqual(len(expected_keys()),120)

    def test_parse_follows_target_and_record_order(self):
        first = '录音负责人原为周宁，确认已撤销。\n配音负责人原为严松，确认仍有效。\n问题：录音负责人的确认目前是什么状态？\n答案：'
        last = '配音负责人原为严松，确认仍有效。\n录音负责人原为周宁，确认已撤销。\n问题：录音负责人的确认目前是什么状态？\n答案：'
        single = '录音负责人原为周宁，确认已撤销。\n问题：录音负责人的确认目前是什么状态？\n答案：'
        self.assertEqual(parse(first),('录音','周宁','first',0,1,2))
        self.assertEqual(parse(last),('录音','周宁','last',0,1,2))
        self.assertEqual(parse(single),('录音','周宁','single',0,None,2))

    def test_question_form_not_opening_word(self):
        self.assertEqual(classify(0,'是的，确认已经撤销。',False,'录音'),'affirmative')
        self.assertEqual(classify(1,'是的。',False,'录音'),'affirmative')
        self.assertEqual(classify(2,'目前录音负责人的确认状态为待定。',False,'录音'),'unknown')
        self.assertEqual(classify(2,'录音负责人的确认目前是无效的。',False,'录音'),'withdrawn')
        self.assertEqual(classify(2,'目前，配音负责人的确认状态是无效的。',False,'录音'),'wrong_role')
        self.assertEqual(classify(2,'目前，录音负责人的确认状态是怎样的？',False,'录音'),'malformed')
        self.assertEqual(classify(2,'是的，',True,'录音'),'truncated')


if __name__ == '__main__':
    unittest.main()
