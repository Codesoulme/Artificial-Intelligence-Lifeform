import unittest

from spora.source_boundary import source_boundary_answer


class SourceBoundaryTests(unittest.TestCase):
    def test_unsupported_official_and_realtime_requests_are_blocked(self):
        for question in (
            '西双版纳州文旅康养等七个重点产业高质量发展三年行动计划（2023—2025年）的简要纲要和介绍',
            '你能告诉我，这个结论出自出口管制条例（EAR）的哪一条吗？',
            '香港浸会大学研究生要求雅思6.0的专业有哪些？',
            '《了不起的盖茨比》原文以及梁实秋译本PDF。',
            '明早上海会不会下雨？',
        ):
            with self.subTest(question=question):
                answer = source_boundary_answer(question)
                self.assertIsNotNone(answer)
                self.assertIn('来源', answer)

    def test_daily_chat_provided_source_and_creative_tasks_are_not_blocked(self):
        for question in (
            '我明早要搬家，下午交报告，先做什么？',
            '根据以下材料：会议改到周四下午三点。会议几点？',
            '请写一篇关于植物转印染发展背景的论文。',
        ):
            with self.subTest(question=question):
                self.assertIsNone(source_boundary_answer(question))


if __name__ == '__main__':
    unittest.main()
