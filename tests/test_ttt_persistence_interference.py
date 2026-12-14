import unittest

from scripts.deepseek_spora_ttt_persistence_interference import exact


class TTTInterferenceProbeTests(unittest.TestCase):
    def test_exact_requires_a_known_target(self):
        self.assertTrue(exact('豆浆。', '豆浆'))
        self.assertFalse(exact('豆浆', None))
        self.assertFalse(exact('我喜欢豆浆', '豆浆'))
        self.assertFalse(exact('咖啡', '豆浆'))


if __name__ == '__main__':
    unittest.main()
