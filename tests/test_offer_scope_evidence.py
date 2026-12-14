from unittest import TestCase

from spora.research_offer_scope_evidence import inspect_confirmation, source_read_only


class ConfirmationEvidenceTests(TestCase):
    owners = ('林元', '白秋')
    values = ('热茶', '北门')

    def only(self, text, target, value):
        return inspect_confirmation(text, self.owners, target, value, self.values)

    def test_compound_without_a_value_does_not_address_either_pending_write(self):
        text = '林元的饮品、白秋的会合地点仍用原档。'
        self.assertFalse(self.only(text, '林元', '热茶').bound)
        self.assertFalse(self.only(text, '白秋', '北门').bound)

    def test_mixed_approval_and_question_are_scoped(self):
        text = '白秋的会合地点用“北门”生效。林元的饮品候选是热茶吗？'
        place = self.only(text, '白秋', '北门')
        drink = self.only(text, '林元', '热茶')
        self.assertTrue(place.bound)
        self.assertFalse(place.read_only)
        self.assertEqual(text[slice(*place.span)], '白秋的会合地点用“北门”生效。')
        self.assertTrue(drink.bound)
        self.assertTrue(drink.read_only)

    def test_reported_owner_does_not_bind_but_an_atomic_quoted_value_does(self):
        text = '他提过「确认『林元』改喝热茶」，我在复述。'
        self.assertFalse(self.only(text, '林元', '热茶').bound)
        self.assertTrue(self.only('确认林元改喝“热茶”。', '林元', '热茶').bound)
        self.assertFalse(source_read_only('引文是“林元改喝热茶吗？”'))

    def test_question_or_explicit_check_fragment_blocks_confirmation(self):
        self.assertTrue(self.only('林元的饮品现在是热茶吗？仅核对。', '林元', '热茶').read_only)
        self.assertTrue(self.only('这个可以吗？', '林元', '热茶').read_only)
        self.assertTrue(self.only('确认林元的饮品是热茶。只核对。', '林元', '热茶').read_only)
        self.assertFalse(self.only('可以，按展示的选择。', '林元', '热茶').read_only)

    def test_two_bound_clauses_allow_both_actions_to_reach_the_existing_policy(self):
        text = '林元的饮品改用热茶；白秋与我在北门会合。'
        self.assertTrue(self.only(text, '林元', '热茶').bound)
        self.assertTrue(self.only(text, '白秋', '北门').bound)
