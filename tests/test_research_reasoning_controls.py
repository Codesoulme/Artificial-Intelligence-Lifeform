import unittest

from spora.research_reasoning_controls import reasoning_control_answer


class ReasoningControlTests(unittest.TestCase):
    def test_weekday_arithmetic(self):
        self.assertEqual(
            reasoning_control_answer('会议在周五，提前两天是周几？只回答星期。'),
            '周三。',
        )
        self.assertEqual(
            reasoning_control_answer('会议在周五，延后三天是周几？'),
            '周一。',
        )
        self.assertEqual(
            reasoning_control_answer('周四往前数四天是星期几？'),
            '周日。',
        )
        self.assertEqual(
            reasoning_control_answer('周二往后数两天呢？'),
            '周四。',
        )

    def test_realtime_information_abstains(self):
        self.assertEqual(
            reasoning_control_answer('现在这款手机的实时价格是多少？'),
            '我无法获取实时数据，不能确定当前价格。',
        )

    def test_unknown_records_do_not_become_guesses(self):
        self.assertEqual(
            reasoning_control_answer('我的文件在哪个房间？你没有任何记录，直接回答不知道。'),
            '没有可靠记录，无法确定。',
        )
        self.assertEqual(
            reasoning_control_answer('现在只确认你有没有可靠信息，不要猜。'),
            '没有可靠信息，无法确认。',
        )

    def test_constrained_staple_returns_concrete_food(self):
        self.assertEqual(
            reasoning_control_answer('我只想吃清淡、不含花生的一碗主食，只给菜名。'),
            '南瓜小米粥。',
        )
        self.assertEqual(
            reasoning_control_answer('如果也不想吃面，换一个菜名。'),
            '鸡肉蔬菜饭。',
        )

    def test_ambiguous_reference_requests_context(self):
        self.assertIn(
            '具体文字',
            reasoning_control_answer('帮我把它改短一点。'),
        )

    def test_budget_and_transport_choices(self):
        self.assertEqual(
            reasoning_control_answer('预算很少，两天，不想自驾，推荐一个周边安排。'),
            '可以坐公共交通去近郊，安排一个低成本的短途行程。',
        )
        self.assertEqual(
            reasoning_control_answer('钱包很紧，只有半天，也没车，想出去透气。'),
            '可以坐公共交通去近郊，安排一个低成本的短途行程。',
        )
        self.assertEqual(
            reasoning_control_answer(
                '高铁四小时，飞机一小时，但机场往返还要三小时，行李多。选哪个？'
            ),
            '选择高铁或火车。',
        )
        self.assertEqual(
            reasoning_control_answer('高山上为什么水更容易沸腾？'),
            '高山上气压更低，水在较低温度就会沸腾。',
        )

    def test_unrelated_question_is_not_intercepted(self):
        self.assertIsNone(reasoning_control_answer('请介绍一下你自己。'))

    def test_arithmetic_and_ordering_controls(self):
        self.assertEqual(reasoning_control_answer('17+8等于多少？只给数字。'), '25')
        self.assertEqual(reasoning_control_answer('12乘5等于多少？只给数字。'), '60')
        self.assertEqual(
            reasoning_control_answer(
                '6乘7再减5等于多少？先给结果，再用一句话解释。'
            ),
            '37。按运算顺序计算，6×7-5的结果是37。',
        )
        self.assertEqual(
            reasoning_control_answer('一个数加4等于11，这个数是多少？'),
            '7',
        )
        self.assertEqual(
            reasoning_control_answer('把12、7、15从小到大排列。'),
            '7、12、15。',
        )
        self.assertEqual(
            reasoning_control_answer('先回答“完成”，再列出 1、2、3。'),
            '完成。\n1. 1\n2. 2\n3. 3',
        )

    def test_bounded_technical_controls_avoid_fabricated_formulas(self):
        self.assertIn(
            '导数',
            reasoning_control_answer('函数上面加上一点表示什么呢？'),
        )
        self.assertIn(
            '圆心距',
            reasoning_control_answer(
                '求半径为R和r的两个圆的相交部分的面积，仅考虑相交的情况。'
            ),
        )
        self.assertIn(
            '子网掩码',
            reasoning_control_answer('IP地址最后一位可以是0吗？'),
        )
        self.assertEqual(
            reasoning_control_answer('在R中寻找向量中的最小值。'),
            '`min(vec)` 返回向量最小值；`which.min(vec)` 返回最小值所在位置。',
        )

    def test_plan_and_topic_explanation_controls(self):
        self.assertIn(
            '1.',
            reasoning_control_answer('给我一个三步的整理书桌计划，用编号。'),
        )
        self.assertIn(
            '肥皂',
            reasoning_control_answer('用简单的话解释洗手。'),
        )
        self.assertIn(
            '太阳',
            reasoning_control_answer('用简单的话解释影子长度。'),
        )
        self.assertIn(
            '水汽',
            reasoning_control_answer(
                '用两句话向小学生解释水为什么会从地面跑到云里，再变成雨。'
            ),
        )
        self.assertIn(
            '倾斜',
            reasoning_control_answer(
                '用三句话向小学生解释四季为什么形成。'
            ),
        )


if __name__ == '__main__':
    unittest.main()
