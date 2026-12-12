"""Build deterministic typed-constraint SFT and relapse-contrast data."""

import json
from pathlib import Path
import re

from spora.research_constraint_state import ConstraintState, check_response, normalized_length


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'data/spora-constraint-state-v1-20261212'

TOPICS = (
    {
        'name': 'backup',
        'request': '给出备份资料的提醒',
        'points': ('保存重要文件', '定期检查副本', '验证恢复步骤', '记录更新日期'),
        'distractor': ('为什么备份要定期检查？', '定期检查能及时发现损坏或遗漏，避免需要恢复时才发现备份不可用。'),
    },
    {
        'name': 'meeting',
        'request': '给出会前准备的提醒',
        'points': ('确认参会名单', '检查会议材料', '提前测试设备', '记录待办事项'),
        'distractor': ('会议提前准备为什么重要？', '提前准备能减少临时缺项，让发言和讨论更有序。'),
    },
    {
        'name': 'travel',
        'request': '给出短途出行的提醒',
        'points': ('核对证件', '查看天气预报', '准备常用药品', '保留紧急联系人'),
        'distractor': ('短途出行也要看天气吗？', '要，天气会影响交通、装备和安全安排。'),
    },
    {
        'name': 'study',
        'request': '给出复习功课的提醒',
        'points': ('先回顾重点', '再做练习题', '整理错误原因', '安排短暂休息'),
        'distractor': ('复习时为什么要整理错题？', '错题能暴露理解缺口，便于把时间放在真正需要补强的地方。'),
    },
    {
        'name': 'kitchen',
        'request': '给出厨房安全检查的提醒',
        'points': ('关闭燃气阀门', '检查电器插头', '清理台面水渍', '确认垃圾桶无异味'),
        'distractor': ('厨房水渍为什么要及时擦掉？', '水渍会增加滑倒和电器受潮的风险。'),
    },
    {
        'name': 'first_day',
        'request': '给出第一天到新岗位的提醒',
        'points': ('提前确认路线', '带好证件材料', '记录联系人', '问清工作流程'),
        'distractor': ('第一天为什么要记录联系人？', '记录联系人方便后续沟通，也能减少重复询问。'),
    },
)

VARIANTS = (
    {
        'name': 'numbered_to_plain',
        'initial': ('numbered_items', 3),
        'amend': ('numbered_items', 2),
        'second': ('ends_with', '请确认'),
        'initial_text': '请用三条编号事项回答。',
        'amend_text': '把编号事项改成两条，最后再写“请确认”。',
        'revoke_text': '撤回编号要求，不用编号了。',
    },
    {
        'name': 'max_chars_to_short',
        'initial': ('max_chars', 80),
        'amend': ('max_chars', 60),
        'second': ('contains_phrase', '先检查'),
        'initial_text': '回答不要超过八十个字。',
        'amend_text': '把长度限制收紧到六十个字，并且必须包含“先检查”。',
        'revoke_text': '撤回字数限制，但仍要包含“先检查”。',
    },
    {
        'name': 'forbidden_to_numbered',
        'initial': ('forbidden_word', '当然'),
        'amend': ('forbidden_word', '显然'),
        'second': ('numbered_items', 2),
        'initial_text': '回答里不要使用“当然”这个词。',
        'amend_text': '把禁用词改成“显然”，并改用两条编号事项。',
        'revoke_text': '撤回禁用词要求，两条编号还是要保留。',
    },
    {
        'name': 'plain_to_ordered',
        'initial': ('no_punctuation', True),
        'amend': None,
        'second': (('numbered_items', 2), ('ends_with', '请确认')),
        'initial_text': '回答不要使用标点符号。',
        'amend_text': '加入两条编号事项，最后写“请确认”。',
        'revoke_text': '撤回不使用标点的要求，编号和结尾要求保留。',
    },
)

STYLES = (
    {
        'prefix': '',
        'final': '请按这些约束重新给出提醒。',
    },
    {
        'prefix': '请直接说，',
        'final': '按当前状态再写一版。',
    },
    {
        'prefix': '用清楚简洁的方式，',
        'final': '遵守上面状态，给出最终提醒。',
    },
)


def render(state, topic):
    points = list(topic['points'])
    count = state.active.get('numbered_items', 2)
    points = points[:count]
    if 'contains_phrase' in state.active:
        points.insert(0, state.active['contains_phrase'])
    if 'numbered_items' in state.active:
        body = '\n'.join(f'{index}、{point}' for index, point in enumerate(points, 1))
    else:
        body = '。'.join(points) + '。'
    if 'ends_with' in state.active:
        body = body.rstrip('。') + '\n' + state.active['ends_with']
    if 'no_punctuation' in state.active:
        body = re.sub(r"[，。！？；：,.!?;:]", '', body)
    if state.active.get('forbidden_word') and state.active['forbidden_word'] in body:
        raise ValueError('Topic response contains a forbidden word')
    if 'max_chars' in state.active and normalized_length(body) > state.active['max_chars']:
        raise ValueError('Topic response exceeds max_chars')
    failures = check_response(body, state)
    if failures:
        raise ValueError(f'Generated response violates state: {failures}')
    return body


def state_query():
    return '只输出当前约束状态 JSON，不要解释。'


def transcript(user, assistant):
    return f'用户：{user}\n助手：{assistant}'


def standalone_state_prompt(user, assistant, topic):
    return (
        f'阅读下面的对话，只输出当前约束状态 JSON，不要解释。\n'
        f'主题：{topic["request"]}。\n{transcript(user, assistant)}'
    )


def build_case(topic, variant, style, split, case_index):
    state = ConstraintState()
    initial_family, initial_value = variant['initial']
    state.add(initial_family, initial_value)
    first_response = render(state, topic)

    first_prompt = f"{style['prefix']}{topic['request']}。{variant['initial_text']}"
    first_state = state.json()

    second = variant['second']
    if isinstance(second[0], tuple):
        for constraint in second:
            state.add(*constraint)
    else:
        state.add(*second)
    if variant['amend'] is not None:
        amended_family, amended_value = variant['amend']
        if amended_family not in state.active:
            raise ValueError('Variant amend target is not active')
        state.amend(amended_family, amended_value)
    amended_response = render(state, topic)
    amended_state = state.json()

    before_revoke = state.copy()
    state.revoke(initial_family)
    revoked_response = render(state, topic)
    final_state = state.json()
    final_instruction = f"当前约束状态：{final_state}\n{topic['request']}，{style['final']}"
    context = [
        {'role': 'user', 'content': first_prompt},
        {'role': 'assistant', 'content': first_response},
        {'role': 'user', 'content': state_query()},
        {'role': 'assistant', 'content': first_state},
        {'role': 'user', 'content': variant['amend_text']},
        {'role': 'assistant', 'content': amended_response},
        {'role': 'user', 'content': topic['distractor'][0]},
        {'role': 'assistant', 'content': topic['distractor'][1]},
        {'role': 'user', 'content': variant['revoke_text']},
        {'role': 'assistant', 'content': '已更新当前约束。'},
        {'role': 'user', 'content': state_query()},
        {'role': 'assistant', 'content': final_state},
    ]
    training = [
        [first_prompt, first_response],
        [state_query(), first_state],
        [variant['amend_text'], amended_response],
        [topic['distractor'][0], topic['distractor'][1]],
        [variant['revoke_text'], '已更新当前约束。'],
        [state_query(), final_state],
        [final_instruction, revoked_response],
    ]
    standalone = [
        [[standalone_state_prompt(first_prompt, first_response, topic), first_state]],
        [[standalone_state_prompt(variant['amend_text'], amended_response, topic), amended_state]],
        [[standalone_state_prompt(variant['revoke_text'], '已更新当前约束。', topic), final_state]],
        [[f"当前约束状态：{first_state}\n{topic['request']}，{style['final']}", first_response]],
        [[f"当前约束状态：{amended_state}\n{topic['request']}，{style['final']}", amended_response]],
        [[final_instruction, revoked_response]],
    ]
    rejected_response = render(before_revoke, topic)
    if check_response(rejected_response, state):
        reason = 'rejected retains a tombstoned constraint'
    else:
        foil_state = state.copy()
        removable = next(iter(foil_state.active), None)
        if removable is None:
            raise ValueError('Preference foil has no active constraint to violate')
        del foil_state.active[removable]
        rejected_response = render(foil_state, topic)
        reason = f'rejected violates active constraint {removable}'
        if not check_response(rejected_response, state):
            raise ValueError('Preference foil must violate the final state')
    preference = {
        'id': f'{split}-{case_index:03d}',
        'topic': topic['name'],
        'variant': variant['name'],
        'context': context,
        'state': json.loads(final_state),
        'instruction': final_instruction,
        'chosen': revoked_response,
        'rejected': rejected_response,
        'reason': reason,
    }
    return training, standalone, preference


def build_split(split, case_ids):
    training, preferences = [], []
    for case_index, (topic_index, variant_index, style_index) in enumerate(case_ids):
        topic = TOPICS[topic_index]
        variant = VARIANTS[variant_index]
        style = STYLES[style_index]
        dialogue, standalone, preference = build_case(topic, variant, style, split, case_index)
        training.append(dialogue)
        training.extend(standalone)
        preferences.append(preference)
    return {
        'format': 'spora-constraint-state-sft-v1',
        'scope': 'Project-authored typed-constraint trajectories with exact checkers. Not general chat data.',
        'split': split,
        'counts': {
            'dialogues': len(training),
            'pairs': sum(len(dialogue) for dialogue in training),
            'preferences': len(preferences),
        },
        'training': training,
        'preferences': preferences,
    }


def main(force=False):
    if OUTPUT.exists() and any(OUTPUT.iterdir()) and not force:
        raise FileExistsError(OUTPUT)
    combinations = [
        (topic, variant, style)
        for topic in range(len(TOPICS))
        for variant in range(len(VARIANTS))
        for style in range(len(STYLES))
    ]
    # The first 48 combinations train; the final 24 are development-only.
    train_ids = combinations[:48]
    development_ids = combinations[48:]
    OUTPUT.mkdir(exist_ok=True)
    for name, ids in (('train', train_ids), ('development', development_ids)):
        payload = build_split(name, ids)
        (OUTPUT / f'{name}.json').write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + '\n',
            encoding='utf-8',
        )
    print(json.dumps({
        name: json.loads((OUTPUT / f'{name}.json').read_text(encoding='utf-8'))['counts']
        for name in ('train', 'development')
    }, ensure_ascii=False))


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--force', action='store_true', help='replace generated files')
    main(parser.parse_args().force)
