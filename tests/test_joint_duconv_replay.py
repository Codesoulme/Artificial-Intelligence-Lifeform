import unittest

from scripts.deepseek_spora_joint_duconv_replay import convert_training


class JointDuconvReplayTests(unittest.TestCase):
    def test_weak_subjects_and_overlap_checked(self):
        sample = [{'question': '小李喜欢喝茶', 'subject': '小李', 'group': 'weak_single'}]
        self.assertEqual(convert_training(sample, set())[0]['spans'], [(0, 2)])
        with self.assertRaisesRegex(ValueError, 'overlaps'):
            convert_training(sample, {'小李喜欢喝茶'})
        sample[0]['question'] = '小李问小李'
        with self.assertRaisesRegex(ValueError, 'subject'):
            convert_training(sample, set())


if __name__ == '__main__':
    unittest.main()
