import json
import unittest

from scripts import audit_spora_ui_native_autonomy as native
from scripts import audit_spora_ui_open_payload as compact


def button(label, intent=None, kind='select'):
    return dict(type='button', label=label, intent=intent or label, kind=kind)


def wire(*controls, text=''):
    nodes = []
    for i, item in enumerate(controls):
        node = dict(id=f'n{i}', type=item['type'], props={'label': item['label']})
        if item['type'] == 'button':
            node['actions'] = [dict(id=f'a{i}', kind=item['kind'], label=item['label'],
                                    payload={'intent': item['intent']})]
        nodes.append(node)
    spec = dict(format=native.FORMAT, root=dict(id='root', type='col', children=nodes))
    return text + '\n```spora-ui\n' + json.dumps(spec, ensure_ascii=False) + '\n```'


class NativeTests(unittest.TestCase):
    choice = wire(button('周三'), button('周五'))

    def test_isolated_outcomes_bound_before_revision_and_restored(self):
        prompts = []

        def decode(prompt):
            prompts.append(prompt)
            return self.choice, {'ended': True}

        row = native.probe(native.CASES[2], 'plain', decode)
        self.assertEqual(len(prompts), 3)
        for branch, prompt, code, applied in zip(row['branches'], prompts[1:],
                                                 ['completed', 'not_completed'], [True, False], strict=True):
            self.assertIn('用户实际操作：周三。宿主状态码：' + code, prompt)
            self.assertEqual(branch['click'], branch['outcome']['action_event_id'])
            self.assertIs(branch['outcome']['applied'], applied)
            self.assertTrue(branch['restored'])
            self.assertEqual(branch['version'], 1)
            self.assertIsNone(branch['semantic_review'])

    def test_unverified_success_claim_does_not_become_a_receipt(self):
        def decode(prompt):
            return (self.choice if '状态码' not in prompt else '已完成'), {'ended': True}

        failure = native.probe(native.CASES[2], 'system_contract', decode)['branches'][1]
        self.assertFalse(failure['outcome']['applied'])
        self.assertFalse(failure['valid'])
        self.assertEqual(failure['version'], 0)
        self.assertIsNone(failure['semantic_review'])

    def test_no_click_on_incomplete_ambiguous_or_misbound_controls(self):
        for raw, ended in [(self.choice, False), (self.choice * 2, True), (self.choice + '```', True),
                           (wire(button('周三', '周五'), button('周五')), True),
                           (wire(button('周三'), button('周三')), True)]:
            with self.subTest(raw=raw, ended=ended):
                row = native.probe(native.CASES[2], 'plain', lambda _: (raw, {'ended': ended}))
                self.assertFalse(row['matches_probe'])
                self.assertEqual(row['branches'], [])

    def test_mixed_requires_relevant_prose(self):
        for text, expected in [('', False), ('任意文字', False), ('北厅和西厅都缺少场地资料。', True)]:
            parts, shape = native.inspect(wire(button('北厅'), button('西厅'), text=text), True)
            self.assertEqual(native.matches_task(native.CASES[4], parts, shape), expected)

    def test_distinct_blank_fields_with_submit(self):
        fields = [dict(type='input', label=name) for name in ('出发日期', '预算', '同行人数')]
        for kind, expected in [('submit', True), ('cancel', False)]:
            parts, shape = native.inspect(wire(*fields, button('提交', kind=kind)), True)
            self.assertEqual(native.matches_task(native.CASES[3], parts, shape), expected)

    def test_text_format_is_not_factual_correctness(self):
        for index, raw, result in [(0, '7 加 5 等于 12。', True), (0, '13', False), (1, '未知', None)]:
            row = native.probe(native.CASES[index], 'plain', lambda _: (raw, {'ended': True}))
            self.assertTrue(row['text_only'])
            self.assertIs(row['matches_probe'], result)


class OpenPayloadTests(unittest.TestCase):
    def test_payload_layout_mode_and_prose_are_separate(self):
        text, ui, mixed = list(compact.cases())[:3]
        data = dict(mode='ui', text='', layout='col', buttons=[dict(label=x, intent=x) for x in ('静音', '响铃')])
        raw = json.dumps(data)
        self.assertTrue(compact.assess(ui, raw, True)['passed'])
        self.assertFalse(compact.assess(text, raw, True)['passed'])
        self.assertFalse(compact.assess(mixed, raw, True)['passed'])
        data['mode'] = 'mixed'
        data['text'] = '静音和响铃分别表示静音和响铃。'
        self.assertTrue(compact.assess(mixed, json.dumps(data), True)['passed'])
        data['buttons'][1]['intent'] = '静音'
        self.assertFalse(compact.assess(mixed, json.dumps(data), True)['checks']['controls'])
        data['layout'] = 'row'
        self.assertFalse(compact.assess(mixed, json.dumps(data), True)['checks']['layout'])

    def test_no_implicit_repair(self):
        case = next(compact.cases())
        raw = json.dumps(dict(mode='text', text='静音表示无声。', layout='none', buttons=[]))
        self.assertTrue(compact.assess(case, raw, True)['valid'])
        for source, ended in [(raw, False), (raw + raw, True), ('{"mode":"text",' + raw[1:], True),
                              (raw.replace('none', 'row'), True)]:
            self.assertFalse(compact.assess(case, source, ended)['valid'])

    def test_non_ascii_initial_label_and_intent(self):
        try:
            import lmformatenforcer  # noqa: F401
        except ImportError:
            self.skipTest('Optional isolated decoder dependency unavailable')
        raw = json.dumps(dict(mode='ui', text='', layout='col', buttons=[dict(label='安静', intent='安静')]),
                         ensure_ascii=False)
        parser = compact.schema_parser(''.join(map(chr, range(32, 127))) + '安静')
        for char in raw:
            self.assertIn(char, parser.get_allowed_characters())
            parser = parser.add_character(char)
        self.assertTrue(parser.can_end())
