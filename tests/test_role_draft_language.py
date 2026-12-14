import unittest

from spora.research_role_draft_language import DraftInstruction, concerns_draft, parse_draft_instruction


class RoleDraftLanguageTests(unittest.TestCase):
    roles = ('核单', '贴封条')

    def test_paired_staging_and_grounded_reference(self):
        pair = parse_draft_instruction('核单地点补成东楼，贴封条场地改到西馆。', self.roles, self.roles)
        self.assertEqual(pair, DraftInstruction('stage', locations=(('核单', '东楼'), ('贴封条', '西馆'))))
        text = '把剩下那项的地点补成北桥。'
        self.assertIsNone(parse_draft_instruction(text, self.roles, self.roles))
        self.assertEqual(parse_draft_instruction(text, self.roles, ('贴封条',)),
                         DraftInstruction('stage', locations=(('贴封条', '北桥'),)))

    def test_confirmation_and_retraction_require_direct_statements(self):
        self.assertEqual(parse_draft_instruction('这份地点草案现在可以一起提交。', self.roles, ()),
                         DraftInstruction('confirm'))
        self.assertEqual(parse_draft_instruction('麻烦只确认贴封条这项。', self.roles, ()),
                         DraftInstruction('confirm', ('贴封条',)))
        self.assertEqual(parse_draft_instruction('当前地点草案作废。', self.roles, ()), DraftInstruction('retract'))
        for text in ('现在能不能提交这份地点草案？', '如果现在确认草案会发生什么？', '请翻译「提交这份地点草案」。',
                     '先不确认这份地点草案。', '暂不确认草案。', '撤回草案是什么意思？',
                     '核单改到东楼或者北桥。', '有人说核单改到东楼。', '发票的地点改到北桥。',
                     '核单改到东楼，核单补成北桥。'):
            with self.subTest(text=text):
                self.assertIsNone(parse_draft_instruction(text, self.roles, ()))

    def test_status_follows_the_draft_scope_without_intercepting_language_tasks(self):
        self.assertTrue(concerns_draft('这份草案可以提交吗？', self.roles))
        self.assertTrue(concerns_draft('核单地点改到东楼或者北桥。', self.roles))
        self.assertTrue(concerns_draft('确认这份地点草案。', ()))
        self.assertFalse(concerns_draft('请翻译「确认这份地点草案」。', self.roles))
        self.assertFalse(concerns_draft('帮我拟一份简历草案。', self.roles))
        self.assertFalse(concerns_draft('这份草案可以提交吗？', ()))
