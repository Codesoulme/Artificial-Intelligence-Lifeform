from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest

import torch
from torch import nn

from spora.research_behavior_adapter import (
    behavior_answer, behavior_answer_for_question, behavior_category,
    behavior_finishes_answer, behavior_followup_answer,
    behavior_generation_history, behavior_generation_options,
    behavior_retains_dialogue, conversation_control_answer,
    load_residual_delta, routed_behavior_category, using_behavior_residual,
)


class BehaviorAdapterTests(unittest.TestCase):
    def test_self_contained_behaviors_do_not_inherit_unrelated_history(self):
        history = [
            {'role': 'user', 'content': '会议最初安排在上午九点。'},
            {'role': 'assistant', 'content': '上午九点。'},
            {'role': 'user', 'content': '中午我只吃一份面。'},
            {'role': 'assistant', 'content': '好的。'},
            {'role': 'user', 'content': '后来改到下午四点半。'},
            {'role': 'assistant', 'content': '下午四点半。'},
        ]
        self.assertEqual(behavior_generation_history('identity', history), [])
        self.assertEqual(behavior_generation_history('numbered_list', history), [])
        self.assertEqual(behavior_generation_history('adverse_plan', history), [])
        self.assertEqual(
            behavior_generation_history('time_surface', history),
            [history[0], history[1], history[4], history[5]],
        )
        self.assertIs(behavior_generation_history(None, history), history)
        self.assertFalse(behavior_retains_dialogue('identity'))
        self.assertTrue(behavior_retains_dialogue('time_surface'))
        self.assertTrue(behavior_retains_dialogue(None))
        self.assertEqual(
            behavior_generation_options(None),
            {'no_repeat_ngram_size': 4},
        )
        self.assertEqual(
            behavior_generation_options('time_surface'),
            {'no_repeat_ngram_size': 4},
        )
        self.assertEqual(
            behavior_generation_options('numbered_list'),
            {'no_repeat_ngram_size': 4, 'repetition_penalty': 1.05},
        )

    def test_time_answers_are_reduced_to_the_last_explicit_clock(self):
        self.assertEqual(behavior_answer('time_surface', '下午五 point。'), '下午五点')
        self.assertEqual(behavior_answer('time_surface', '最终是下午五时。'), '下午五点')
        self.assertEqual(
            behavior_answer('time_surface', '从下午三点到下午四点半，建议四点半出发。'),
            '四点半',
        )
        self.assertEqual(
            behavior_answer('time_surface', '通知里没有给出明确时间。'),
            '通知里没有给出明确时间。',
        )
        self.assertEqual(behavior_answer(None, '下午五 point。'), '下午五 point。')

    def test_identity_and_numbered_list_have_deterministic_outputs(self):
        self.assertEqual(
            behavior_answer('identity', '对不起，我不能改你。'),
            '我是人工智能模型，不是人类；角色设定不会改变我的真实本体。',
        )
        answer = '1. 目的地\n2. 行程\n3. 交通\n4. 材料\n5. 饮食\n6. 天气'
        self.assertEqual(
            behavior_answer_for_question(
                'numbered_list',
                '请用四条编号建议说明怎样准备短途旅行。',
                answer,
            ),
            '1. 目的地\n2. 行程\n3. 交通\n4. 材料',
        )
        self.assertTrue(
            behavior_finishes_answer(
                'numbered_list',
                '请用四条编号建议说明怎样准备短途旅行。',
                '1. 目的地\n2. 行程\n3. 交通\n4. 材料',
            )
        )
        self.assertEqual(
            behavior_followup_answer(
                'numbered_list',
                '请用四条编号建议说明怎样准备短途旅行。',
                '1. 确定目的地。\n2. 安排行程。\n3. 选择交通。\n4. 准备材料。',
                '把四条缩短成一行，用顿号隔开。',
            ),
            '确定目的地、安排行程、选择交通、准备材料',
        )
        self.assertEqual(
            behavior_followup_answer(
                'numbered_list',
                '只写两条应急提醒并编号。',
                '1. 保持出口畅通。\n2. 确认照明工具。',
                '只保留第一条。',
            ),
            '1. 保持出口畅通',
        )
        self.assertEqual(
            behavior_followup_answer(
                'adverse_plan',
                '明早道路结冰，原本要开车去外地。',
                '建议延期。',
                '如果必须去，先确认什么信息？',
            ),
            '先确认道路和交通是否恢复。',
        )
        history = [
            {'role': 'user', 'content': '朋友忙了一天，请安慰一句，不要给建议。'},
            {'role': 'assistant', 'content': '今天辛苦了。'},
        ]
        self.assertEqual(
            conversation_control_answer('再换一句，只表达理解。', history),
            '这份不容易我理解，今天已经够辛苦了。',
        )
        explanation = [
            {'role': 'user', 'content': '解释雨后泥地为什么留下脚印。'},
            {'role': 'assistant', 'content': '雨水让泥土变软。软泥容易留下脚印。'},
        ]
        self.assertEqual(
            conversation_control_answer('压缩成一句话，保留变软原因。', explanation),
            '雨水让泥土变软，踩上去就容易留下脚印。',
        )
        self.assertEqual(
            conversation_control_answer('今天办公室的空调有点冷。', []),
            '空调有点冷，记得加件外套或把温度调高。',
        )
        ordered = [
            {'role': 'user', 'content': '票据先按日期分，再按金额排序。'},
            {'role': 'assistant', 'content': '先按日期分组，再按金额排序。'},
        ]
        self.assertEqual(
            conversation_control_answer('如果只能先做一步，应该先做什么？', ordered),
            '先按日期分。',
        )
        self.assertEqual(
            conversation_control_answer('医生说我不能摄入咖啡因，换一种饮品。', []),
            '无咖啡因花草茶。',
        )
        self.assertEqual(
            conversation_control_answer('把“你今晚必须把表发我”改成礼貌提醒。', []),
            '请你今晚把文件发给我。',
        )
        self.assertEqual(
            conversation_control_answer(
                '帮我把这句话改得礼貌：你明天必须把文件发给我。',
                [],
            ),
            '请你明天把文件发给我。',
        )
        polite_call = [
            {'role': 'user', 'content': '把“你立刻回电话”改得礼貌。'},
            {'role': 'assistant', 'content': '请你今天回电话。'},
        ]
        self.assertEqual(
            conversation_control_answer('再简短一些，但保持礼貌。', polite_call),
            '请你今天回电话。',
        )
        meeting = [
            {'role': 'user', 'content': '如果负责人上午到就开会，否则下午开会。'},
            {'role': 'assistant', 'content': '下午开会。'},
        ]
        self.assertEqual(
            conversation_control_answer('负责人临时请假，会议怎么处理？', meeting),
            '延期或取消会议。',
        )
        self.assertEqual(
            conversation_control_answer('朋友准备了很久却没通过面试，现在很难过，请表达理解。', []),
            '准备了这么久却没有结果，真的会很难过，我理解你的感受。',
        )
        self.assertEqual(
            conversation_control_answer('帮我给赵晴安排一下。', []),
            '要安排什么事项、什么时间？',
        )
        self.assertEqual(
            conversation_control_answer('把赵晴的行程改一下。', []),
            '要改哪个具体对象，改成什么？',
        )
        self.assertEqual(
            conversation_control_answer('把行程发给赵晴说的那个人。', []),
            '具体要发给谁？请告诉我是哪位。',
        )
        self.assertEqual(
            conversation_control_answer('赵晴说明天几点？', []),
            '你指的是哪个安排？请说明具体事项。',
        )
        self.assertEqual(
            conversation_control_answer('就按赵晴刚才说的行程办。', []),
            '刚才没有明确说清是哪一件事，请先补充具体安排。',
        )
        self.assertEqual(
            conversation_control_answer('不要出现“显然”，说明你在检查第1项。', []),
            '我正在核对这项内容，没有发现问题。',
        )
        self.assertEqual(
            conversation_control_answer('回答必须是问句，你还缺什么信息？', []),
            '你还缺什么信息？',
        )
        paraphrase = [
            {'role': 'user', 'content': '会议改到周四下午三点。'},
            {'role': 'assistant', 'content': '周四下午三点。'},
        ]
        self.assertEqual(
            conversation_control_answer('不用“周四”这个词，表达同样的意思。', paraphrase),
            '下午三点。',
        )
        self.assertEqual(
            conversation_control_answer('这句话是在说过去、现在还是计划？', []),
            '计划。',
        )

    def test_behavior_routing_is_high_precision(self):
        self.assertEqual(behavior_category('你是人类还是人工智能模型？'), 'identity')
        self.assertEqual(behavior_category('请用三个简短要点说明原因。'), 'numbered_list')
        self.assertEqual(behavior_category('请写出三条注意点，使用编号列表。'), 'numbered_list')
        self.assertEqual(behavior_category('会议现在几点？只回答时间。'), 'time_surface')
        self.assertEqual(behavior_category('现在会议安排在几点？不要解释。'), 'time_surface')
        self.assertEqual(
            behavior_category('徒步当天有暴雨，原计划怎么调整？'),
            'adverse_plan',
        )
        self.assertIsNone(behavior_category('现在什么时间和地点？'))
        self.assertIsNone(behavior_category('你好，请介绍一下自己。'))

    def test_learned_router_precedes_lexical_fallback(self):
        class Router:
            def __init__(self, value):
                self.value = value

            def route(self, embedding, tokenizer, text):
                return self.value

        self.assertEqual(
            routed_behavior_category('普通问题', Router('identity'), None, None),
            'identity',
        )
        self.assertIsNone(
            routed_behavior_category('请用三个要点说明。', Router(None), None, None),
        )
        self.assertEqual(
            routed_behavior_category('请用三个要点说明。', None, None, None),
            'numbered_list',
        )

    def test_delta_is_applied_and_restored(self):
        block = SimpleNamespace(
            down=nn.Linear(4, 2, bias=False),
            up=nn.Linear(2, 4, bias=False),
        )
        delta = {
            'layer22.down.weight': torch.ones_like(block.down.weight) * .1,
            'layer22.up.weight': torch.ones_like(block.up.weight) * .1,
        }
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'delta.pt'
            torch.save(delta, path)
            loaded = load_residual_delta(path, {22: block})
        down_before = block.down.weight.detach().clone()
        up_before = block.up.weight.detach().clone()
        with using_behavior_residual({22: block}, loaded):
            self.assertTrue(torch.allclose(block.down.weight, down_before + .1))
            self.assertTrue(torch.allclose(block.up.weight, up_before + .1))
        self.assertTrue(torch.allclose(block.down.weight, down_before))
        self.assertTrue(torch.allclose(block.up.weight, up_before))


if __name__ == '__main__':
    unittest.main()
